"""Keep original edit factors and the single composed adapter for each candidate."""
from functools import lru_cache
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
import time

from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
import torch

from ..inference.adapters import write_adapter
from ..session.protocol import PROTOCOL
from . import edits
from .parameters import ParameterStore


ADAPTER_ISSUE_FILENAME = "adapter_issue.json"
ADAPTER_ISSUE_FILENAMES = ("deployment_issue.json", "adapter_issue.json")


def model_key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError("invalid model identifier")
    return value


def _publish_candidate(directory, write_files):
    """Retry only the file transaction, with the same validated edit and candidate identity."""
    for delay in (1, 2, 4, 8, 15, 30, None):
        try:
            with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".candidate-") as temp:
                stage = Path(temp)
                write_files(stage)
                # Surface delayed quota errors before the completed registry directory becomes visible.
                for artifact in stage.rglob("*"):
                    if artifact.is_file():
                        with artifact.open("r+b") as output:
                            os.fsync(output.fileno())
                stage.rename(directory)
            return
        except (OSError, SafetensorError) as exc:
            if isinstance(exc, OSError):
                capacity_error = exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", 122))
            else:
                capacity_error = (str(exc).startswith("Error while serializing:") and
                                  re.search(r"\(os error (28|122)\)$", str(exc)) is not None)
            if not capacity_error or delay is None:
                raise
            time.sleep(delay)


class Models:
    def __init__(self, checkpoint, root, *, allow_float32=True, source=None):
        self.checkpoint = Path(checkpoint)
        self.root = Path(root)
        self.allow_float32 = allow_float32
        self.source = Path(source) if source is not None else None
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()

    def directory(self, model):
        return self.root / model_key(model)

    def _stored_directory(self, model):
        directory = self.directory(model)
        if self.source is not None and not directory.exists():
            return self.source / directory.name
        return directory

    def adapter(self, model):
        if model == "base":
            return None
        path = self._stored_directory(model) / "adapter"
        if not (path / "adapter_config.json").is_file():
            raise ValueError(f"missing model adapter: {model}")
        return path

    @lru_cache(maxsize=8)
    def store(self, model):
        return ParameterStore(self.checkpoint, self.adapter(model), allow_float32=self.allow_float32)

    @lru_cache(maxsize=1024)
    def norm(self, model, name):
        store = self.store(model)
        meta = store.metadata[name]
        total = 0.0
        for first in range(0, meta["shape"][0], meta["tile_rows"]):
            tile = store.read_tile(name, first, dtype=torch.float64)
            total += float(torch.linalg.vector_norm(tile, dtype=torch.float64)) ** 2
        return total ** 0.5

    def factors(self, model):
        data = load_file(str(self._stored_directory(model) / "edit.safetensors"))
        return {key[:-2]: (value, data[key[:-2] + ".A"])
                for key, value in data.items() if key.endswith(".B")}

    def lineage(self, model):
        chain = []
        while model != "base":
            directory = self._stored_directory(model)
            chain.append(self.factors(model))
            model = json.loads((directory / "model.json").read_text())["parent"]
        return chain[::-1]

    def candidate(self, parent, edit, label):
        """Return (model, None) for a valid proposal or (None, reason) for a rejected one."""
        model_key(label)
        store = self.store(parent)
        shapes = {name: info["shape"] for name, info in store.metadata.items()
                  if re.fullmatch(PROTOCOL.editable, name)}
        if not isinstance(edit, dict) or not edit:
            return None, "the edit must be a non-empty dict of name -> (B, A)"
        if any(name not in shapes for name in edit):
            return None, "only the listed down-projection matrices can be edited"
        for pair in edit.values():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return None, "each edit must contain a pair of floating factors"
            if any(not torch.as_tensor(factor).is_floating_point() for factor in pair):
                return None, "edit factors must be real floating tensors"
        norms = {name: self.norm(parent, name) for name in edit}
        reason = edits.check_self_edit(edit, shapes, norms)
        if reason:
            return None, reason
        digest = hashlib.sha256(parent.encode())
        tensors = {}
        for name in sorted(edit):
            for component, factor in zip(("B", "A"), edit[name], strict=True):
                key = name + "." + component
                tensor = torch.as_tensor(factor).detach().cpu().contiguous()
                digest.update(json.dumps([key, list(tensor.shape), str(tensor.dtype)]).encode())
                digest.update(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
                tensors[key] = tensor.clone()
        model = label + "-" + digest.hexdigest()
        directory = self.directory(model)
        with self.lock:
            if not directory.is_dir():
                lineage = [*self.lineage(parent), edit]
                ranks = {}
                for step in lineage:
                    for name, (left, _) in step.items():
                        ranks[name] = ranks.get(name, 0) + left.shape[1]
                description = {"parent": parent, "matrices": edits.describe(edit, norms)}

                def write_files(stage):
                    save_file(tensors, str(stage / "edit.safetensors"))
                    if max(ranks.values()) <= 256:
                        write_adapter(self.checkpoint, stage / "adapter", lineage)
                    else:
                        # A scientifically valid increment remains recoverable for an exact rebase.
                        (stage / ADAPTER_ISSUE_FILENAME).write_text(json.dumps(
                            {"parent": parent, "candidate": model, "composed_ranks": ranks, "serving_cap": 256}) + "\n")
                    (stage / "model.json").write_text(json.dumps(description, allow_nan=False) + "\n")

                _publish_candidate(directory, write_files)
            if any((directory / filename).is_file() for filename in ADAPTER_ISSUE_FILENAMES):
                raise RuntimeError(f"accepted edit {model} retained with its parent; composed adapter exceeds serving rank 256")
        return model, None

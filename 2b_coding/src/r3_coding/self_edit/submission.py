"""Validate coding weight edits and expose trusted practice and submission callbacks."""

from pathlib import Path
import re
import tempfile

import torch
from safetensors.torch import load_file, save_file

from r3_coding.self_edit.edits import check_self_edit, describe, served
from r3_coding.session.protocol import PROTOCOL


def reference_norm(store, name):
    entry = store.metadata[name]
    squared = 0.0
    for first in range(0, entry["shape"][0], entry["tile_rows"]):
        tile = store.read_tile(name, first, dtype=torch.float64)
        squared += tile.square().sum().item()
    return squared ** 0.5


class CodingSession:
    """Trusted practice and submission callbacks for the existing jailed Python tool."""

    def __init__(self, store, diagnosis, practice, config, evaluate, capture):
        self.store = store
        self.diagnosis = diagnosis
        self.practice = {case["id"]: case for case in practice}
        if len(self.practice) != len(practice):
            raise ValueError("duplicate practice problem ID")
        self.editable = tuple(config["editable"])
        if (not self.editable or len(self.editable) != len(set(self.editable))
                or any(name not in store.metadata or not re.fullmatch(PROTOCOL.editable, name)
                       for name in self.editable)):
            raise ValueError("editable must list valid distinct down-projection names")
        self.shapes = {name: store.metadata[name]["shape"] for name in self.editable}
        self.norms = {}
        self.evaluate = evaluate
        self.capture = capture
        self.rank_limit = config.get("max_rank", 32)
        self.norm_limit = config.get("max_rel_norm", 0.1)
        self.practice_batch = config.get("practice_batch", 32)
        self.practice_passes = config.get("practice_passes", 20)
        if (not 1 <= self.rank_limit <= PROTOCOL.max_rank
                or not 0 < self.norm_limit <= PROTOCOL.max_rel_norm
                or min(self.practice_passes, self.practice_batch) < 1):
            raise ValueError("invalid proposal edit or practice limits")
        self.call_audit = []
        self.practice_audit = []
        self.candidate = None
        self.report = None
        self.evidence = []
        self.target_name = config.get("target_name", "Qwen3.8-27B")
        self.arch = config.get("architecture",
                               "Qwen3.8-27B coding editor, including its previously accepted edits. "
                               "Parameter reads are read-only BF16 views of the active parent.")

    def validate(self, edit):
        if not isinstance(edit, dict) or not edit or edit.keys() - self.shapes.keys():
            raise ValueError("edit must be a nonempty mapping over the editable matrices")
        for name in edit:
            if name not in self.norms:
                self.norms[name] = reference_norm(self.store, name)
        error = check_self_edit(edit, self.shapes, self.norms, max_rank=self.rank_limit,
                                max_rel_norm=self.norm_limit)
        if error:
            raise ValueError(error)
        metrics = describe(edit, self.norms)
        if not any(matrix["rank"] > 0 and matrix["rel_norm"] > 0 for matrix in metrics.values()):
            raise ValueError("edit must change at least one matrix")
        return served(edit), metrics

    def forward(self, ids, edit, capture):
        if (not isinstance(ids, list) or not 0 < len(ids) <= self.practice_batch
                or any(not isinstance(case_id, str) or case_id not in self.practice for case_id in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("forward takes a list of distinct visible practice IDs within the batch limit")
        if len(self.practice_audit) >= self.practice_passes:
            raise ValueError("practice pass budget exhausted")
        if capture is not None and (self.capture is None or not isinstance(capture, list)
                                    or not 1 <= len(capture) <= PROTOCOL.capture_layers
                                    or len(ids) > PROTOCOL.capture_conversations
                                    or any(type(block) is not int or not 0 <= block < 64 for block in capture)
                                    or len(set(capture)) != len(capture)):
            raise ValueError("activation capture requires at most two cases and one to four distinct blocks 0..63")
        if edit is not None:
            edit, _ = self.validate(edit)
        cases = [self.practice[case_id] for case_id in ids]
        try:
            rows = self.capture(edit, cases, capture) if capture is not None else self.evaluate(edit, cases)
        except ValueError as exc:
            raise RuntimeError("practice evaluation failed") from exc
        if len(rows) != len(cases):
            raise RuntimeError("practice service returned an incomplete batch")
        self.practice_audit.append({"ids": ids, "edited": edit is not None, "capture": capture})
        if capture is not None:
            return [{"reply": {"id": case["id"], "question": case["question"]}, **row}
                    for case, row in zip(cases, rows)]
        return [{"reply": row} for row in rows]

    def rollout(self, edit, record):
        return "Use forward(practice_ids, edit) for scored practice generations."

    def submit(self, edit, report):
        if not isinstance(report, str) or not report.strip() or len(report) > 4000:
            return "report must be nonempty text no longer than 4,000 characters"
        self.candidate, metrics = self.validate(edit)
        self.report = {"text": report, "matrices": metrics}
        return "saved"


def load_submission(path):
    values = load_file(path)
    names = [key.removesuffix(".B") for key in values if key.endswith(".B")]
    if not names or set(values) != {name + suffix for name in names for suffix in (".A", ".B")}:
        raise ValueError("malformed saved coding proposal")
    return {name: (values[name + ".B"], values[name + ".A"]) for name in names}


def save_submission(path, edit):
    tensors = {name + suffix: torch.as_tensor(value).contiguous()
               for name, pair in edit.items() for suffix, value in zip((".B", ".A"), pair)}
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        save_file(tensors, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

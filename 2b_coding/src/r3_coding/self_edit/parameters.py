"""Serve the verified target's BF16 parameter values to an isolated self-edit session."""
import json
import math
import os
from pathlib import Path
import re
import time

from safetensors import safe_open
import torch

from ..session.protocol import PROTOCOL


class ParameterStore:
    """Read only checkpoint headers at startup. Keep the base and adapter outside the worker."""

    def __init__(self, cache, adapter_dir=None, *, tile_bytes=16 << 20, allow_float32=False):
        self.cache = Path(cache)
        index = self.cache / "model.safetensors.index.json"
        self.shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        self.metadata = {}
        for shard in set(self.shards.values()):
            with safe_open(self.cache / shard, framework="pt", backend="pread") as source:
                for name in source.keys():
                    item = source.get_slice(name)
                    shape = item.get_shape()
                    dtype = item.get_dtype()
                    supported = dtype == "BF16" or (allow_float32 and dtype == "F32"
                                                     and not re.fullmatch(PROTOCOL.editable, name))
                    if self.shards.get(name) != shard or not supported or not all(shape) or not shape:
                        raise ValueError(f"unexpected parameter in the base checkpoint: {name}")
                    rows = tile_bytes // (2 * math.prod(shape[1:]))
                    if rows < 1:
                        raise ValueError(f"one row of {name} exceeds the parameter tile size")
                    self.metadata[name] = {"shape": shape, "tile_rows": min(rows, shape[0])}
        if self.metadata.keys() != self.shards.keys():
            raise ValueError("parameter names differ between the index and checkpoint shards")
        self.adapter = None
        self.pairs = {}
        self.last_factors = None
        if adapter_dir is not None:
            self._open_adapter(Path(adapter_dir))

    def _open_adapter(self, directory):
        config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
        rank = config["r"]
        if (config["lora_alpha"] != rank or config.get("use_rslora") or config.get("use_dora")
                or config.get("rank_pattern") or config.get("alpha_pattern") or config.get("fan_in_fan_out")):
            raise ValueError("expected the composed scale-one PEFT adapter")
        self.adapter = directory / "adapter_model.safetensors"
        with safe_open(self.adapter, framework="pt", backend="pread") as source:
            keys = set(source.keys())
            consumed = set()
            for name, entry in self.metadata.items():
                if not re.fullmatch(PROTOCOL.editable, name):
                    continue
                prefix = "base_model.model." + name.removesuffix(".weight")
                b, a = prefix + ".lora_B.weight", prefix + ".lora_A.weight"
                if b not in keys and a not in keys:
                    continue
                out_dim, in_dim = entry["shape"]
                for key, expected in ((b, [out_dim, rank]), (a, [rank, in_dim])):
                    if key not in keys:
                        raise ValueError(f"missing composed adapter factor: {key}")
                    item = source.get_slice(key)
                    if item.get_shape() != expected or item.get_dtype() != "BF16":
                        raise ValueError(f"unexpected composed adapter factor: {key}")
                self.pairs[name] = (b, a)
                consumed.update((b, a))
            if consumed != keys:
                raise ValueError("the composed adapter contains an unsupported parameter")

    def _factors(self, name):
        cached = self.last_factors
        if cached is not None and cached[0] == name:
            return cached[1], cached[2]
        with safe_open(self.adapter, framework="pt", backend="pread") as source:
            b, a = (source.get_tensor(key).float() for key in self.pairs[name])
        self.last_factors = (name, b, a)
        return b, a

    def prepare(self, public, arch):
        (public / "parameters.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        (public / "ARCH.md").write_text(arch, encoding="utf-8")

    def read_tile(self, name, first, *, dtype=None):
        """Read base plus stored adapter. Public tiles use BF16."""
        if not isinstance(name, str) or name not in self.metadata:
            raise KeyError("unknown parameter")
        entry = self.metadata[name]
        rows, shape = entry["tile_rows"], entry["shape"]
        if type(first) is not int or not 0 <= first < shape[0] or first % rows:
            raise IndexError("invalid parameter tile")
        stop = min(first + rows, shape[0])
        with safe_open(self.cache / self.shards[name], framework="pt", backend="pread") as source:
            value = source.get_slice(name)[first:stop]
        if name in self.pairs:
            b, a = self._factors(name)
            work_dtype = dtype or torch.float32
            # Public tiles match the Transformers worker. Norms request the unrounded sum in FP64.
            return torch.addmm(value.to(work_dtype), b[first:stop].to(work_dtype),
                               a.to(work_dtype)).to(dtype or torch.bfloat16)
        return value.to(dtype or torch.bfloat16)

    def publish(self, event, *, public, scratch):
        """Serve exactly one known-name row tile, through a fixed file on the read-only input mount."""
        if event.get("op") != "read_parameter":
            return "unknown parameter"
        try:
            value = self.read_tile(event.get("name"), event.get("first_row"))
        except (KeyError, IndexError) as exc:
            return exc.args[0]
        part = scratch / "parameter.part"
        with part.open("wb") as stream:
            stream.write(memoryview(value.contiguous().reshape(-1).view(torch.uint8).numpy()))
        # Windows can hold the destination briefly after a reader closes it.
        destination = public / "parameter.bin"
        for attempt in range(5):
            try:
                os.replace(part, destination)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
        return {"rows": value.shape[0]}

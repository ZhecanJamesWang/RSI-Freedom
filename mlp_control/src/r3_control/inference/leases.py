"""Lease and evict dynamic adapters on one local vLLM service."""
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from threading import Condition

from ..session.protocol import PROTOCOL
from .client import sampling_defaults
from .server import request


def model_alias(path):
    if path is None:
        return PROTOCOL.model
    return "edit-" + sha256(os.fsencode(Path(path).resolve(strict=True))).hexdigest()


class AdapterLeases:
    def __init__(self, endpoint, limit, *, base_model=PROTOCOL.model):
        self.endpoint = endpoint
        self.limit = limit
        self.base_model = base_model
        self.active = OrderedDict()
        self.changed = Condition()
        self.broken = False
        self.discard_body = False

    def unload(self, alias):
        request(self.endpoint + "/unload_lora_adapter", {"lora_name": alias}, discard_body=self.discard_body)

    @contextmanager
    def lease(self, path):
        if path is None:
            yield self.endpoint, self.base_model
            return
        path = Path(path).resolve(strict=True)
        alias = model_alias(path)
        with self.changed:
            while alias not in self.active and len(self.active) == self.limit and not self.broken:
                idle = next((key for key, refs in self.active.items() if refs == 0), None)
                if idle is None:
                    self.changed.wait()
                else:
                    try:
                        self.unload(idle)
                    except Exception:
                        self.broken = True
                        self.changed.notify_all()
                        raise
                    del self.active[idle]
            if self.broken:
                raise RuntimeError("adapter registry is unavailable after a failed unload")
            if alias not in self.active:
                try:
                    request(self.endpoint + "/load_lora_adapter", {"lora_name": alias, "lora_path": str(path)},
                            discard_body=self.discard_body)
                except Exception:
                    # Recover a registration whose response was lost before exposing capacity again.
                    try:
                        if alias in {m["id"] for m in request(self.endpoint + "/models")["data"]}:
                            self.unload(alias)
                    except Exception:
                        self.broken = True
                    self.changed.notify_all()
                    raise
                self.active[alias] = 0
            self.active[alias] += 1
            self.active.move_to_end(alias)
        try:
            yield self.endpoint, alias
        finally:
            with self.changed:
                self.active[alias] -= 1
                self.changed.notify_all()


class OuterService:
    def __init__(self, endpoint, model_dir, config):
        self.sampling = sampling_defaults(model_dir)
        self.native = bool(config.get("reasoning_config"))
        self.adapters = AdapterLeases(endpoint, config["max_loras"])

    def lease(self, model_path_or_none):
        return self.adapters.lease(model_path_or_none)

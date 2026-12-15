"""Lease and evict dynamic adapters on one local vLLM service."""
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Condition

from ..session.protocol import PROTOCOL
from .server import request, serve


_SERVICES = ContextVar("coding_services", default=None)
REASONING = {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}


@contextmanager
def reuse_services(directory):
    """Keep the editor and target alive across tasks in a single CLI invocation."""
    with ExitStack() as stack:
        token = _SERVICES.set((stack, {}, directory))
        try:
            yield
        finally:
            _SERVICES.reset(token)


@contextmanager
def service(config, directory, rank):
    if config.get("family", "qwen") != "qwen":
        raise ValueError("the coding experiment requires a Qwen model")
    settings = {**config["serving"], "reasoning_config": REASONING, "max_lora_rank": rank,
                "max_loras": 1, "lora_target_modules": ["down_proj"]}
    base_model = config.get("model", "base")
    model = Path(config["model_path"])
    child_env = None
    if config.get("evaluation_mode"):
        child_env = os.environ.copy()
        child_env.pop("VLLM_BATCH_INVARIANT", None)
    pool = _SERVICES.get()
    if pool is None:
        with serve(model, settings, directory, base_model=base_model, child_env=child_env) as (url, _):
            yield AdapterLeases(url + "/v1", 1, base_model=base_model)
        return
    stack, active, root = pool
    key = (model, base_model, rank, config.get("evaluation_mode"), json.dumps(settings, sort_keys=True))
    if key not in active:
        server = serve(model, settings, root / str(len(active)), base_model=base_model, child_env=child_env)
        url, _ = stack.enter_context(server)
        active[key] = AdapterLeases(url + "/v1", 1, base_model=base_model)
    yield active[key]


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
        self.discard_body = True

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

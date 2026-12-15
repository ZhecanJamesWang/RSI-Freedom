"""Transport for reading parameters, uploading patches, and returning isolated tool replies."""
import base64
import binascii
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from ..session.protocol import PROTOCOL

CHUNK_BYTES = 512 << 10
JSON_BYTES = 64 << 20
DTYPES = {name: getattr(torch, name) for name in ("float16", "bfloat16", "float32", "float64")}
OPS = ("read_parameter", "outer_begin", "outer_chunk", "outer_finish")


class InputError(ValueError):
    """A request the worker can correct; the session stays open."""


def public_record(record):
    return {"messages": record["messages"],
            "outcome": {k: record["outcome"][k] for k in ("score", "valid", "end", "turns")}}


class UploadBroker:
    fields_by_action = {"submit": {"report"}}

    def __init__(self, task, public, scratch):
        self.task, self.public, self.scratch = task, public, scratch
        if not hasattr(task, "call_audit"):
            task.call_audit = []
        self.upload = None
        self.action = None
        task.store.prepare(public, task.arch)
        with (public / "evidence.json").open("w", encoding="utf-8") as out:
            json.dump([public_record(record) for record in task.evidence], out, allow_nan=False)

    def current_call(self):
        return self.task.call_audit[-1] if self.task.call_audit else None

    def note_rejection(self, reason):
        entry = self.current_call()
        if entry is not None:
            # The evaluator may quote an arbitrary supplied parameter name.
            if reason.endswith(" is not an editable matrix"):
                reason = "parameter is not an editable matrix"
            counts = entry["rejections"]
            counts[reason] = counts.get(reason, 0) + 1

    def close_upload(self):
        if self.upload is not None:
            self.upload.close()
            self.upload = None

    def _validate_upload(self, action, count, live):
        if action in ("forward", "rollout"):
            raise InputError("live forward and rollout are disabled; read the archived evidence")
        if action != "submit" or type(count) is not int or not 0 < count <= JSON_BYTES:
            raise InputError("invalid outer request or request JSON exceeds 64 MiB")
        if live != []:
            raise InputError("invalid capture references")

    def begin(self, event):
        self.close_upload()
        action, count, edit = event.get("action"), event.get("json_bytes"), event.get("edit")
        self._validate_upload(action, count, event.get("live"))
        factors = None
        size = count
        if edit is not None:
            if not isinstance(edit, dict) or len(edit) > len(self.task.store.metadata):
                raise InputError("edit must map parameter names to factor pairs")
            factors = {}
            for name, pair in edit.items():
                metadata = self.task.store.metadata.get(name)
                if not metadata or not re.fullmatch(PROTOCOL.editable, name):
                    raise InputError(f"{name!r} is not an editable matrix")
                if not isinstance(pair, list) or len(pair) != 2:
                    raise InputError("expected two floating matrices per edited parameter")
                out_dim, in_dim = metadata["shape"]
                specs = []
                for descriptor in pair:
                    if not isinstance(descriptor, list) or len(descriptor) != 3:
                        raise InputError("invalid factor descriptor")
                    dtype, rows, cols = descriptor
                    if (not isinstance(dtype, str) or dtype not in DTYPES or type(rows) is not int
                            or type(cols) is not int or min(rows, cols) < 1):
                        raise InputError("expected two floating matrices per edited parameter")
                    specs.append((DTYPES[dtype], rows, cols))
                (_, br, rank), (_, ar, ac) = specs
                if br != out_dim or ac != in_dim or ar != rank or rank > PROTOCOL.max_rank:
                    raise InputError(f"{name}: expected B [{out_dim}, r] and A [r, {in_dim}], "
                                     f"with rank 1 to {PROTOCOL.max_rank}")
                factors[name] = specs
                size += sum(dtype.itemsize * rows * cols for dtype, rows, cols in specs)
        self.action, self.json_size, self.size, self.factors = action, count, size, factors
        self.upload = tempfile.TemporaryFile(dir=self.scratch)

    def chunk(self, event):
        text = event.get("data")
        if self.upload is None or not isinstance(text, str) or len(text) > 4 * ((CHUNK_BYTES + 2) // 3):
            raise InputError("invalid outer upload chunk")
        try:
            data = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            raise InputError("invalid outer upload encoding") from None
        if not 0 < len(data) <= CHUNK_BYTES or self.upload.tell() + len(data) > self.size:
            raise InputError("outer upload exceeds its declared size")
        self.upload.write(data)

    def finish(self):
        if self.upload is None or self.upload.tell() != self.size:
            raise InputError("incomplete outer upload")
        self.upload.seek(0)
        try:
            fields = json.loads(self.upload.read(self.json_size))
        except (ValueError, RecursionError):
            raise InputError("invalid outer request JSON") from None
        if not isinstance(fields, dict) or set(fields) != self.fields_by_action[self.action]:
            raise InputError("invalid fields for outer task operation")
        edit = None
        if self.factors is not None:
            edit = {}
            for name, specs in self.factors.items():
                pair = []
                for dtype, rows, cols in specs:
                    tensor = torch.empty((rows, cols), dtype=dtype)
                    raw = tensor.reshape(-1).view(torch.uint8).numpy()
                    if self.upload.readinto(raw) != raw.nbytes:
                        raise InputError("incomplete factor payload")
                    pair.append(tensor)
                edit[name] = tuple(pair)
        self.close_upload()
        try:
            value = self._run_task(edit, fields)
        except ValueError as exc:
            # Task callback validation; service and filesystem failures propagate separately.
            raise InputError(str(exc)) from None
        value = self._prepare_reply(value)
        payload = json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
        if len(payload) > JSON_BYTES:
            raise InputError("outer reply JSON exceeds 64 MiB")
        part = self.scratch / "reply.part"
        part.write_bytes(payload)
        os.replace(part, self.public / "outer_reply.json")
        entry = self.current_call()
        if entry is not None:
            self._record_reply(entry, value, edit, fields)

    def _run_task(self, edit, fields):
        return self.task.submit(edit, fields["report"])

    def _prepare_reply(self, value):
        return value

    def _record_reply(self, entry, value, edit, fields):
        if self.action == "submit":
            if value == "saved":
                entry["saved"] = True
            elif isinstance(value, str):
                self.note_rejection(value)

    def request(self, event):
        if event["op"] == "read_parameter":
            return self.task.store.publish(event, public=self.public, scratch=self.scratch)
        try:
            if event["op"] == "outer_begin":
                self.action = event.get("action")
                self.begin(event)
            elif event["op"] == "outer_chunk":
                self.chunk(event)
            elif event["op"] == "outer_finish":
                self.finish()
            else:
                raise InputError("unknown outer operation")
        except InputError as exc:
            if self.action == "submit":
                self.note_rejection(str(exc))
            self.close_upload()
            return {"error": str(exc)}
        return "ok"

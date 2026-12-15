"""Add diagnostic forward calls, rollouts and activation capture to the patch broker."""
import os
import time

import torch

from .broker_transport import JSON_BYTES, OPS as OPS, InputError, UploadBroker, public_record

CAPTURE_BYTES = 32 << 30  # outstanding session-local activation files, released between calls


class OuterBroker(UploadBroker):
    fields_by_action = {"forward": {"inputs", "capture"}, "rollout": {"record"}, "submit": {"report"}}

    def __init__(self, task, public, scratch):
        super().__init__(task, public, scratch)
        self.started_at = None
        self.captures = {}
        self.next_capture = 0

    def begin(self, event):
        self.started_at = time.monotonic()
        super().begin(event)

    def _validate_upload(self, action, count, live):
        if action not in ("forward", "rollout", "submit") or type(count) is not int or not 0 < count <= JSON_BYTES:
            raise InputError("invalid outer request or request JSON exceeds 64 MiB")
        if not isinstance(live, list) or len(live) > 256 or any(type(i) != int for i in live):
            raise InputError("invalid capture references")
        for number in self.captures.keys() - set(live):
            path, _ = self.captures.pop(number)
            path.unlink()

    def _run_task(self, edit, fields):
        if self.action == "forward":
            return self.task.forward(fields["inputs"], edit, fields["capture"])
        if self.action == "rollout":
            return self.task.rollout(edit, fields["record"])
        return super()._run_task(edit, fields)

    def _prepare_reply(self, value):
        if self.action == "forward" and not isinstance(value, str):
            return self.pack_forward(value)
        if self.action == "rollout" and not isinstance(value, str):
            return public_record(value)
        return value

    def _record_reply(self, entry, value, edit, fields):
        super()._record_reply(entry, value, edit, fields)
        if self.action == "rollout" and isinstance(value, dict):
            timing = {"edited": edit is not None, "seconds": time.monotonic() - self.started_at}
            if hasattr(self.task, "instances"):
                timing["instance"] = self.task.instances[fields["record"]]
            entry.setdefault("rollout_seconds", []).append(timing)

    def pack_forward(self, result):
        rows = []
        nbytes = 0
        tensors = []
        number = self.next_capture
        for item in result:
            row = {"reply": item["reply"]}
            if "activations" in item:
                tokens = item["tokens"]
                row["tokens"] = tokens.tolist() if isinstance(tokens, torch.Tensor) else tokens
                for key in ("assistant_mask", "turn_spans"):
                    if key in item:
                        row[key] = item[key]
                blocks = []
                for block, tensor in item["activations"].items():
                    if (type(block) is not int or not isinstance(tensor, torch.Tensor) or tensor.ndim != 2
                            or tensor.dtype != torch.bfloat16 or tensor.device.type != "cpu"
                            or tensor.shape[0] != len(row["tokens"])):
                        raise RuntimeError("capture service returned an invalid block")
                    blocks.append([block, nbytes, list(tensor.shape)])
                    nbytes += tensor.nbytes
                    tensors.append(tensor)
                row["capture"] = [number, blocks]
            rows.append(row)
        if tensors:
            if len(self.captures) >= 256 or nbytes + sum(size for _, size in self.captures.values()) > CAPTURE_BYTES:
                raise InputError("session capture storage is full; release earlier forward results")
            part = self.scratch / "capture.part"
            with part.open("wb") as stream:
                for tensor in tensors:
                    for chunk in tensor.detach().split(max(1, (16 << 20) // max(1, 2 * tensor.shape[1]))):
                        stream.write(memoryview(chunk.contiguous().reshape(-1).view(torch.uint8).numpy()))
            path = self.public / f"capture-{number}.bin"
            os.replace(part, path)
            self.captures[number] = (path, nbytes)
            self.next_capture += 1
        return rows

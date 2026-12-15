"""Python tool process; start through the isolated launcher with public inputs only."""
import base64
from collections.abc import Mapping
import contextlib
import io
import json
import signal
import sys
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

class CallInterrupted(BaseException):
    """Stop only the current execution on the supervisor's interrupt."""


class TargetParameters(Mapping):
    """Each lookup returns a private CPU tensor of the current target's weights."""

    def __init__(self, public, request):
        self.public = public
        self.metadata = json.loads((public / "parameters.json").read_text())
        self.request = request

    def __len__(self):
        return len(self.metadata)

    def __iter__(self):
        return iter(self.metadata)

    def __contains__(self, name):
        return name in self.metadata

    def __getitem__(self, name):
        import torch

        entry = self.metadata[name]
        shape, rows = entry["shape"], entry["tile_rows"]
        tensor = torch.empty(shape, dtype=torch.bfloat16)
        for first in range(0, shape[0], rows):
            stop = min(first + rows, shape[0])
            result = self.request({"op": "read_parameter", "name": name, "first_row": first})
            if result != {"rows": stop - first}:
                raise RuntimeError("could not read target parameter")
            dest = tensor[first:stop].reshape(-1).view(torch.uint8).numpy()
            with (self.public / "parameter.bin").open("rb") as tile:
                if tile.readinto(dest) != dest.nbytes or tile.read(1):
                    raise RuntimeError("unexpected parameter tile length")
        return tensor


class CaptureFile:
    def __init__(self, public, number):
        self.path = public / f"capture-{number}.bin"


class CapturedBlocks(Mapping):
    """Integer block IDs to private CPU BF16 tensors. Load only the block a caller uses."""

    def __init__(self, file, blocks):
        self.file = file
        self.blocks = {block: (start, shape) for block, start, shape in blocks}
        self.loaded = {}

    def __len__(self):
        return len(self.blocks)

    def __iter__(self):
        return iter(self.blocks)

    def __contains__(self, block):
        return block in self.blocks

    def __getitem__(self, block):
        import torch

        if block in self.loaded:
            return self.loaded[block]
        start, shape = self.blocks[block]
        value = torch.empty(shape, dtype=torch.bfloat16)
        raw = value.reshape(-1).view(torch.uint8).numpy()
        with self.file.path.open("rb") as stream:
            stream.seek(start)
            if stream.readinto(raw) != raw.nbytes:
                raise RuntimeError("incomplete activation block")
        self.loaded[block] = value
        if len(self.loaded) == len(self.blocks):
            self.file = None
        return value


def outer_names(public, request, audit=None):
    import torch

    evidence = json.loads((public / "evidence.json").read_text(encoding="utf-8"))
    live = weakref.WeakValueDictionary()

    def send(event):
        response = request(event)
        if response != "ok":
            message = response.get("error") if isinstance(response, dict) else response
            error = ValueError(str(message))
            error.outer_broker_rejection = True
            raise error

    def upload(buffer):
        view = memoryview(buffer).cast("B")
        for first in range(0, len(view), 512 << 10):
            tile = view[first:first + (512 << 10)]
            send({"op": "outer_chunk", "data": base64.b64encode(tile).decode("ascii")})

    def call(action, edit, fields):
        descriptor = None
        factors = []
        if edit is not None:
            if not isinstance(edit, dict):
                raise ValueError("edit must map parameter names to factor pairs")
            descriptor = {}
            for name, pair in edit.items():
                if not isinstance(name, str) or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("edit must map parameter names to factor pairs")
                descriptor[name] = []
                for tensor in pair:
                    if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2
                            or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
                        raise ValueError("edit factors must be floating matrices")
                    descriptor[name].append([str(tensor.dtype).removeprefix("torch."), *tensor.shape])
                    factors.append(tensor)
        payload = json.dumps(fields, allow_nan=False, ensure_ascii=False).encode("utf-8")
        send({"op": "outer_begin", "action": action, "json_bytes": len(payload),
              "edit": descriptor, "live": list(live)})
        upload(payload)
        for tensor in factors:
            upload(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        send({"op": "outer_finish"})
        value = json.loads((public / "outer_reply.json").read_text(encoding="utf-8"))
        if action == "forward" and isinstance(value, list):
            for row in value:
                if "capture" in row:
                    number, blocks = row.pop("capture")
                    file = live.get(number)
                    if file is None:
                        file = CaptureFile(public, number)
                        live[number] = file
                    row["activations"] = CapturedBlocks(file, blocks)
        return value

    def forward(inputs, edit=None, capture=None):
        if audit is not None:
            audit["forward"] = True
        return call("forward", edit, {"inputs": inputs, "capture": capture})

    def rollout(edit=None, record=None):
        if audit is not None:
            audit["base_rollout" if edit is None else "edited_rollout"] = True
        return call("rollout", edit, {"record": record})

    def submit(edit, report):
        try:
            return call("submit", edit, {"report": report})
        except (TypeError, ValueError) as exc:
            if audit is not None and not getattr(exc, "outer_broker_rejection", False):
                counts = audit.setdefault("rejections", {})
                reason = str(exc)
                if reason not in ("edit must map parameter names to factor pairs", "edit factors must be floating matrices"):
                    reason = "outer submission could not be serialized"
                counts[reason] = counts.get(reason, 0) + 1
            return str(exc)

    return dict(evidence=evidence, forward=forward, rollout=rollout, submit=submit)


def session_names(public, channel, reply, audit):
    def request(event):
        return evaluator_rpc(channel, reply, event)

    params = TargetParameters(public, request)
    arch = (public / "ARCH.md").read_text(encoding="utf-8")
    names = {"target": SimpleNamespace(params=params, arch=arch)}
    names.update(outer_names(public, request, audit))
    return names


def evaluator_rpc(channel, reply, message):
    # CPython runs Python-level signal handlers on the main thread, even if a native
    # numerical thread received the signal. Defer the exception across the whole frame.
    interrupted = False

    def defer(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGUSR1, defer)
    try:
        print(json.dumps(message, allow_nan=False), file=channel, flush=True)
        response = reply.readline()
    finally:
        signal.signal(signal.SIGUSR1, previous)
    if interrupted:
        raise CallInterrupted
    return json.loads(response)


def serve_session(namespace, channel, reply, cap, audit=None):
    def interrupt(signum, frame):
        raise CallInterrupted

    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    print(json.dumps({"op": "ready"}), file=channel, flush=True)
    for line in reply:
        if audit is not None:
            audit.clear()
        source = json.loads(line)["code"]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                signal.signal(signal.SIGUSR1, interrupt)
                exec(compile(source, "<python>", "exec"), namespace)
            except CallInterrupted:
                pass  # The supervisor supplies the frozen timeout message.
            except Exception:
                if audit is not None:
                    audit["traceback"] = True
                traceback.print_exc()
            finally:
                signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        output = printed.getvalue()
        # The trusted runner does the final cut to the frozen output cap.
        if len(output) > 2 * cap:
            output = output[:cap] + f"\n... [{len(output) - 2 * cap} characters omitted] ...\n" + output[-cap:]
        result = {"op": "result", "output": output}
        if audit is not None:
            result["audit"] = audit
        print(json.dumps(result), file=channel, flush=True)


def main():
    import scipy  # noqa: F401 - check the numerical environment before the ready handshake
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        public = Path(sys.argv[1])
        audit = {}
        namespace = session_names(public, sys.stdout, sys.stdin, audit)
        serve_session(namespace, sys.stdout, sys.stdin, int(sys.argv[2]), audit)


if __name__ == "__main__":
    main()

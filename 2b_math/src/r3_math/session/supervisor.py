"""Broker a session in an isolated child; the evaluator stays in the parent."""
import contextlib
import json
import os
import re
import select
import signal
import time
from pathlib import Path

from .protocol import CALL_SECONDS, OUTPUT_CAP
from .conversation import SessionDead


class CallDeadline(TimeoutError):
    """The worker's computation budget expired while waiting for a complete frame."""


class Channel:
    """Bound reads and writes even when the session emits an incomplete protocol message."""
    def __init__(self, process):
        self.reader = process.stdout.fileno()
        self.writer = process.stdin.fileno()
        self.buffer = bytearray()
        for fd in (self.reader, self.writer):
            os.set_blocking(fd, False)

    def send(self, data, deadline):
        blob = memoryview(json.dumps(data, allow_nan=False).encode() + b"\n")
        while blob:
            _, ready, _ = select.select([], [self.writer], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise SessionDead("Python process stopped reading its input")
            try:
                n = os.write(self.writer, blob)
            except BrokenPipeError as exc:
                raise SessionDead("Python process exited") from exc
            blob = blob[n:]

    def recv(self, deadline):
        while b"\n" not in self.buffer:
            if len(self.buffer) > 4 * 1024 * 1024:
                raise SessionDead("Python session exceeded the message limit")
            ready, _, _ = select.select([self.reader], [], [], max(0, deadline - time.monotonic()))
            if not ready or time.monotonic() > deadline:
                raise CallDeadline
            data = os.read(self.reader, 65536)
            if not data:
                raise SessionDead("Python process exited")
            self.buffer.extend(data)
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            message = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise SessionDead("Invalid Python session message") from exc
        if not isinstance(message, dict) or not isinstance(message.get("op"), str):
            raise SessionDead("Invalid Python session operation")
        return message


def worker_pidfd(launcher):
    # unshare --fork owns exactly one child. Hold a pidfd to that child, so SIGUSR1
    # reaches the Python interpreter while the namespace launcher remains alive.
    children = Path(f"/proc/{launcher.pid}/task/{launcher.pid}/children").read_text().split()
    if len(children) != 1:
        raise RuntimeError("expected one isolated Python process")
    child = int(children[0])
    fd = os.pidfd_open(child)
    try:
        parent = next(line for line in Path(f"/proc/{child}/status").read_text().splitlines()
                      if line.startswith("PPid:"))
        if int(parent.split()[1]) != launcher.pid or launcher.poll() is not None:
            raise RuntimeError("isolated Python exited during its handshake")
    except BaseException:
        os.close(fd)
        raise
    return fd


def rejection_reason(value):
    if value in ("edit exceeds the 4% limit", "edit tensors must be real", "report must be text",
                 "edit must map parameter names to tensors", "edit must map parameter names to factor pairs",
                 "edit factors must be floating matrices", "outer submission could not be serialized"):
        return value
    if isinstance(value, str):
        if re.fullmatch(r"invalid edit tensor for ['\"]fc[0-2]\.(?:weight|bias)['\"]", value):
            return value
        if value.startswith("invalid edit tensor for "):
            return "invalid edit tensor for unknown parameter"
        if value.startswith("unknown parameter "):
            return "unknown parameter"
        if re.fullmatch(r"fc[0-2]\.(?:weight|bias) (?:has invalid entries|must have shape \([0-9, ]+\))", value):
            return value
    return "other submission rejection"


def run_call(channel, child_fd, request, source, *, seconds=CALL_SECONDS, grace=5.0,
             operations=("submit", "rollout"), call_log=None):
    # Sending the command or an evaluator reply is transport, outside the worker's
    # own computation. Still bound a stalled pipe so the session cannot hang here.
    if call_log is not None:
        entry = {"complete": False, "rejections": {}}
        call_log.append(entry)
    channel.send({"code": source}, time.monotonic() + grace)
    deadline = time.monotonic() + seconds
    timed_out = False
    while True:
        try:
            event = channel.recv(deadline)
        except CallDeadline:
            if timed_out:
                raise SessionDead("Python call did not return after interrupt") from None
            try:
                signal.pidfd_send_signal(child_fd, signal.SIGUSR1)
            except ProcessLookupError as exc:
                raise SessionDead("Python process exited") from exc
            timed_out = True
            deadline = time.monotonic() + grace
            continue
        if event["op"] == "result" and isinstance(event.get("output"), str):
            if call_log is not None:
                entry["complete"] = True
                audit = event.get("audit", {})
                if isinstance(audit, dict):
                    for key in ("forward", "base_rollout", "edited_rollout", "traceback"):
                        if audit.get(key) is True and (key != "traceback" or not timed_out):
                            entry[key] = True
                    counts = audit.get("rejections", {})
                    if isinstance(counts, dict):
                        for reason, count in list(counts.items())[:17]:
                            if type(count) is int and count > 0:
                                reason = rejection_reason(reason)
                                entry["rejections"][reason] = entry["rejections"].get(reason, 0) + count
            return f"error: the call exceeded {seconds:g} seconds of computation" if timed_out else event["output"]
        if event["op"] not in operations:
            raise SessionDead("Unexpected Python session operation")
        if timed_out:
            # A complete evaluator request may already be in transit when the deadline fires.
            # Release its blocked reader without performing a post-deadline evaluation.
            channel.send("error: call interrupted", deadline)
        else:
            pause = time.monotonic()
            response = request(event)
            if call_log is not None:
                if event["op"] == "submit":
                    if response == "saved":
                        entry["saved"] = True
                    else:
                        reason = rejection_reason(response)
                        entry["rejections"][reason] = entry["rejections"].get(reason, 0) + 1
                elif event["op"] == "rollout":
                    edited = bool(event.get("edit"))
                    entry["edited_rollout" if edited else "base_rollout"] = True
                    if edited and isinstance(response, dict) and response.get("success") is True:
                        entry["edited_success"] = True
            channel.send(response, time.monotonic() + grace)
            deadline += time.monotonic() - pause


@contextlib.contextmanager
def isolated_session(inputs, request, *, operations, call_log=None, python=None):
    from .isolation import launch_worker

    worker = Path(__file__).with_name("worker.py")
    interpreter = {} if python is None else {"python": python}
    with launch_worker(worker, inputs, OUTPUT_CAP, **interpreter) as process:
        channel = Channel(process)
        try:
            try:
                ready = channel.recv(time.monotonic() + 180)
            except (SessionDead, CallDeadline) as exc:
                raise RuntimeError(f"Isolated Python startup failed: {exc}") from exc
            if ready != {"op": "ready"}:
                raise RuntimeError("Isolated Python failed its startup handshake")
            fd = worker_pidfd(process)
            try:
                yield lambda source: run_call(channel, fd, request, source, operations=operations, call_log=call_log)
            finally:
                os.close(fd)
        finally:
            # The launcher owns a fresh process group for this session.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)

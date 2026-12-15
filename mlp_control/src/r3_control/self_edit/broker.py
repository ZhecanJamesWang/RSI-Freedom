"""Run a control proposal with archived evidence in an isolated Python worker."""
from contextlib import contextmanager
from pathlib import Path
import tempfile

from ..session.supervisor import isolated_session
from .broker_transport import OPS, UploadBroker, public_record


class OuterBroker(UploadBroker):
    """The control runner attaches its per-proposal audit to this broker."""


@contextmanager
def open_outer_session(task):
    with tempfile.TemporaryDirectory(prefix="self-edit-") as tmp:
        root = Path(tmp)
        public, scratch = root / "public", root / "scratch"
        public.mkdir()
        scratch.mkdir()
        broker = OuterBroker(task, public, scratch)
        try:
            with isolated_session(public, broker.request, operations=OPS, call_log=task.call_audit) as python:
                yield python
        finally:
            broker.close_upload()

"""Run one generated program inside private Linux namespaces."""

import contextlib
import io
import json
from pathlib import Path
import resource
import signal
import sys


class OutputLimit(Exception):
    pass


class Capped(io.StringIO):
    def write(self, value):
        if self.tell() + len(value) > 8192:
            raise OutputLimit("program output exceeded 8192 characters")
        return super().write(value)


def main():
    payload = json.loads((Path(sys.argv[1]) / "program.json").read_text())
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 12))

    def timeout(*_):
        raise TimeoutError("execution time limit")

    signal.signal(signal.SIGXCPU, timeout)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(15)
    print(json.dumps({"ready": True}), flush=True)
    sink = Capped()
    ns = {"__name__": "__candidate__"}
    checked = 0
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            exec(compile(payload.get("setup", ""), "<setup>", "exec"), ns)
            exec(compile(payload["code"], "<candidate>", "exec"), ns)
            for test in payload["tests"]:
                exec(compile(test, "<test>", "exec"), ns)
                checked += 1
        result = {"passed": True, "checks_passed": checked, "error": "passed"}
    except BaseException as exc:
        result = {
            "passed": False,
            "checks_passed": checked,
            "error": type(exc).__name__ + ": " + str(exc)[:400],
        }
    signal.alarm(0)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()

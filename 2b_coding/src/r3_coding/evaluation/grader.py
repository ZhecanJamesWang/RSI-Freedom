"""Grade one Python answer in the same Linux isolation used by the editing tools."""

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
from threading import Lock

from r3_coding.session import isolation
from r3_coding.session.protocol import OUTPUT_CAP
from r3_coding.storage import atomic_json, read_json


WORKER = Path(__file__).with_name("code_worker.py")
WALL_LIMIT = 25
_GRADER_LOCK = Lock()


def extract_code(response):
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", response, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    # Only the last code block counts. Never search alternative answers for a passing one.
    return blocks[-1].strip() if blocks else text


def program(case, response):
    code = extract_code(response)
    if case["benchmark"] != "mbpp":
        raise ValueError("Expected MBPP case")
    return {"code": code, "setup": "\n".join(case.get("test_imports", [])), "tests": case["tests"]}


def _failure(error):
    return {"passed": False, "checks_passed": 0, "error": error}


def _valid(result, test_count):
    return (isinstance(result, dict) and type(result.get("passed")) is bool
            and type(result.get("checks_passed")) is int and isinstance(result.get("error"), str)
            and 0 <= result["checks_passed"] <= test_count
            and (not result["passed"] or result["checks_passed"] == test_count))


def _run(payload, python):
    with tempfile.TemporaryDirectory(prefix="coding-grade-") as temporary:
        public = Path(temporary)
        (public / "program.json").write_text(json.dumps(payload), encoding="utf-8")
        with isolation.launch_worker(WORKER, public, OUTPUT_CAP, python=python) as process:
            try:
                raw, _ = process.communicate(timeout=WALL_LIMIT)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                raw, _ = process.communicate()
                if not raw.startswith(b'{"ready": true}'):
                    raise RuntimeError("The isolated grader timed out during startup")
                return _failure("wall timeout")

    # A namespace or interpreter failure must not turn into a wrong answer.
    lines = raw.splitlines()
    if not lines or lines[0] != b'{"ready": true}':
        raise RuntimeError(f"Isolated grader failed to start (exit {process.returncode}): {raw[-1500:]!r}")
    if process.returncode in (-9, -14, -24, 137, 142, 152):
        return _failure("time/memory limit or killed program")
    if process.returncode:
        return _failure(f"program terminated (exit {process.returncode})")
    if len(lines) == 2:
        try:
            result = json.loads(lines[1])
        except ValueError:
            return _failure("invalid executor result")
        if _valid(result, len(payload["tests"])):
            return result
    return _failure("invalid executor result")


def execute(payload, *, cache=None):
    python = str(isolation.PYTHON)
    # Full scoring can generate up to eight answers at once. Run only one grader at a time.
    with _GRADER_LOCK:
        if not cache:
            return _run(payload, python)
        binding = {"payload": payload, "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
                   "isolation_sha256": hashlib.sha256(Path(isolation.__file__).read_bytes()).hexdigest(),
                   "python": python, "wall_limit": WALL_LIMIT}
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        path = Path(cache) / (key + ".json")
        if path.is_file():
            saved = read_json(path)
            if saved["binding"] != binding or not _valid(saved["result"], len(payload["tests"])):
                raise ValueError("Invalid cached grader result")
            return saved["result"]
        result = _run(payload, python)
        atomic_json(path, {"binding": binding, "result": result})
        return result


def grade_case(case, response, *, cache=None):
    if not response.strip():
        return False, "empty answer"
    result = execute(program(case, response), cache=cache)
    return result["passed"], result["error"]

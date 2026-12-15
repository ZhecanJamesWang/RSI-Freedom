"""Run and resume a single paired editing session for each fixed WeightBench case."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import time

from r3_control.session.control import attach_outcome, run_session
from r3_control.session.template import SYSTEM, TOOLS, check_invariance, render
from r3_control.evaluation.cases import read_score
from r3_control.storage import atomic_json

from r3_control.inference.client import ModelServerError, sampling_seed


def run_batch(instances, *, make_task, make_session, make_chat, outer_spec, out_dir, concurrency, model):
    cases = [tuple(instance) for instance in instances]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("expected a nonempty list of distinct sessions")
    out_dir = Path(out_dir)
    records = out_dir / "records"
    records.mkdir(parents=True, exist_ok=True)
    first = make_task(cases[0])
    inner = {"system": SYSTEM, "tools": TOOLS, "prompt": render(first.spec)}
    outer = {"system": SYSTEM, "tools": TOOLS, "prompt": render(outer_spec)}
    check_invariance(inner, outer)

    def evaluate(instance, path):
        started = time.monotonic()
        retry_path = out_dir / "server_failures" / (path.name + ".json")
        failures = json.loads(retry_path.read_bytes()) if retry_path.is_file() else []
        seed = sampling_seed(instance, 0)
        if len(failures) > 2:
            raise ModelServerError(f"Server retry limit exhausted for {instance}: {failures[-1]['error']}")
        while True:
            task = first if instance == cases[0] and not failures else make_task(instance)
            chat = make_chat(seed)
            python_calls = 0

            def tool_call(source):
                nonlocal python_calls
                python_calls += 1
                return python(source)

            try:
                with make_session(task) as python:
                    transcript = run_session(render(task.spec), chat, tool_call)
            except ModelServerError as exc:
                failures.append({"error": str(exc), "responses": getattr(chat, "response_metadata", [])})
                atomic_json(retry_path, failures)
                if len(failures) > 2:
                    raise
                continue
            break
        record = attach_outcome(transcript, **task.outcome())
        if hasattr(task, "call_audit"):
            record["call_audit"] = task.call_audit
        timing = Path(task.directory) / "build_measurements.json"
        if timing.is_file():
            record["build_seconds"] = json.loads(timing.read_bytes())["build_seconds"]
        record.update(instance=instance, repeat=0, model=model, sampling_seed=seed,
                      submission=task.saved_submission(), elapsed_seconds=time.monotonic() - started,
                      python_calls=python_calls, server_failures=failures, response_metadata=chat.response_metadata)
        if getattr(chat, "context_error", None):
            record["context_error"] = chat.context_error
        scratch = path.with_suffix(".tmp")
        with gzip.open(scratch, "wt", encoding="utf-8") as out:
            json.dump(record, out, allow_nan=False)
        scratch.replace(path)

    pending = []
    for case in cases:
        task, level, seed = case
        path = records / f"{task}-L{level}-S{seed}-R0.json.gz"
        if path.is_file():
            read_score(path, case, model)
        else:
            pending.append((case, path))
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(evaluate, case, path) for case, path in pending]
        try:
            for completed, future in enumerate(as_completed(futures), len(cases) - len(pending) + 1):
                future.result()
                print(f"Completed {completed}/{len(cases)} sessions", flush=True)
        finally:
            for future in futures:
                future.cancel()

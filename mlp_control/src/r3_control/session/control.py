"""Run control-task conversations and prepare their isolated tool inputs."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
from typing import Callable

from .conversation import BAD_CALL, CUT_REPLY, ContextLimit, SessionDead, _code, cut
from .protocol import MAX_TURNS, OUTPUT_CAP
from .supervisor import isolated_session
from .template import SYSTEM, TOOLS


END_STATES = ("submitted", "no submission", "turn cap", "context limit", "error")


def _sent(messages: list[dict]) -> list[dict]:
    """The model receives the full conversation, including earlier reasoning."""
    return messages


def run_session(prompt: str, chat: Callable, python: Callable, *, max_turns: int = MAX_TURNS,
                output_cap: int = OUTPUT_CAP) -> dict:
    """Run one session to its end and return the record, without outcome."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    stop, detail, turns = "turn cap", None, 0

    def left() -> str:      # appended to the last result of every turn
        return f"\n[{max_turns - turns} turns left]"

    while turns < max_turns:
        try:
            reply, was_cut = chat(_sent(messages), TOOLS)
        except ContextLimit:
            stop = "context limit"
            break
        turns += 1
        if was_cut:     # a cut reply runs nothing and does not end the session
            messages.append({k: v for k, v in reply.items() if k != "tool_calls"})
            messages.append({"role": "user", "content": CUT_REPLY + left()})
            continue
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            stop = "stopped"
            break
        try:
            for call in calls:
                code = _code(call)
                output = BAD_CALL if code is None else python(code)
                messages.append({"role": "tool", "tool_call_id": call.get("id"),
                                 "content": cut(str(output), output_cap)})
            messages[-1]["content"] += left()
        except SessionDead as error:
            stop, detail = "error", str(error)
            break
    return {"messages": messages, "stop": stop, "turns": turns, "detail": detail}


def attach_outcome(record: dict, *, submitted: bool, valid: bool, score: float, details: dict | None = None) -> dict:
    """Add the fields the editor never sees. `valid`: a saved edit exists and the evaluator accepted it.

    The last saved edit counts however the run ended; a run without a valid edit scores 0.
    """
    end = record["stop"]
    if end == "stopped":
        end = "submitted" if submitted else "no submission"
    outcome = {"score": float(score) if valid else 0.0, "valid": bool(valid), "submitted": bool(submitted),
               "end": end, "turns": record["turns"], "details": details or {}}
    return {**record, "outcome": outcome}


def summarize(records: list[dict]) -> dict:
    """Mean score, valid-edit count and end-state counts of a set of runs."""
    outcomes = [r["outcome"] for r in records]
    return {"n": len(outcomes),
            "mean": sum(o["score"] for o in outcomes) / len(outcomes),
            "valid": sum(o["valid"] for o in outcomes),
            "ends": {end: sum(o["end"] == end for o in outcomes) for end in END_STATES}}


@contextmanager
def open_session(task):
    from weightbench.tracks.tr02_control_lib.specs import SPECS

    public = task.directory / "public"
    with tempfile.TemporaryDirectory(prefix="control-input-") as tmp:
        inputs = Path(tmp)
        for path in [public / "policy.npz", public / "ARCH.md", *public.glob("failure_trajectory*.npz")]:
            shutil.copyfile(path, inputs / path.name)
        scale, shift = SPECS[task.task.id].norm_affine()
        (inputs / "normalization.json").write_text(json.dumps({
            "scale": scale.tolist(), "shift": shift.tolist(), "task_id": task.task.id}))
        task.call_audit = []
        with isolated_session(inputs, task.request, operations=("submit", "rollout"), call_log=task.call_audit) as python:
            yield python

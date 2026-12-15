"""Native proposal prompting, parameter scope, broker receipts and finalization."""
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
import json
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def slot_inputs(protocol, records, source, sampling, generation, *, parent, indices, summary, case_count):
    from r3_control.self_edit.evidence import fixed_task
    from r3_control.session.template import SYSTEM, TOOLS, check_invariance, parse, render, self_edit_spec

    selected = records
    if not selected or len(indices) != len(selected):
        raise ValueError("fixed-set evidence indices do not match the supplied transcripts")
    kinds = ", ".join(dict.fromkeys(parse(r["messages"][1]["content"]).title for r in records))
    spec = self_edit_spec(summary, len(selected), kinds, protocol.model)
    spec = fixed_task(spec, case_count)
    prompt = render(replace(spec, budget=str(protocol.outer_rollouts)))
    system, user = selected[0]["messages"][:2]
    check_invariance({"system": system["content"], "tools": TOOLS, "prompt": user["content"]},
                     {"system": SYSTEM, "tools": TOOLS, "prompt": prompt})
    evidence = [{"instance": r["instance"], "repeat": r["repeat"], "model": r["model"],
                 "sampling_seed": r["sampling_seed"],
                 "outcome": {k: r["outcome"][k] for k in ("score", "valid", "submitted", "end", "turns")}}
                for r in selected]
    identity = {"parent": parent, "proposer": parent, "generation": generation, "attempt": 0, "slot": 0,
                "practice_source": source, "indices": indices, "evidence": evidence,
                "summary": summary, "sampling": sampling}
    return identity, prompt, selected


class EndpointModels:
    """Restrict the proposing session's parameter view and all edited model requests."""

    def __init__(self, models, names):
        self.models, self.names = models, tuple(names)

    def store(self, model):
        view = copy(self.models.store(model))
        view.metadata = {name: view.metadata[name] for name in self.names}
        return view

    def adapter(self, model):
        return self.models.adapter(model)

    def candidate(self, parent, edit, label):
        if isinstance(edit, dict) and any(name not in self.names for name in edit):
            return None, "the edit must use only the two MLP output matrices listed in target.arch"
        return self.models.candidate(parent, edit, label)


def endpoint_binding(requested, model_dir, models, identity, prompt, protocol):
    from r3_control.session.template import parse, render

    config = read(model_dir / "config.json")["text_config"]
    n = config["num_hidden_layers"]
    names = [f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in (0, n - 1)]
    if n < 2 or requested != names:
        raise ValueError("the configured edit names must be the first and last language-model MLP down projections")
    index = read(model_dir / "model.safetensors.index.json")["weight_map"]
    metadata = models.store(identity["parent"]).metadata
    shape = [config["hidden_size"], config["intermediate_size"]]
    if any(name not in index or metadata.get(name, {}).get("shape") != shape for name in names):
        raise ValueError("the selected matrices do not match the checkpoint tensor index or shard shapes")
    spec = parse(prompt)
    original = f"Only {protocol.editable_words} may be edited."
    if spec.limits.count(original) != 1:
        raise ValueError("the archived edit limits lack their expected parameter scope")
    replacement = (f"You may edit either or both of these MLP output matrices: `{names[0]}` and `{names[1]}` "
                   f"(each {shape[0]} x {shape[1]}). These are the two weights available through `target.params`.")
    actual = render(replace(spec, limits=spec.limits.replace(original, replacement)))
    from r3_control.self_edit.evidence import replay_prompt
    scope = {"names": names, "shape": shape}
    return {**identity, "parameter_scope": scope}, replay_prompt(actual, len(identity["fixed_cases"]))


def parameter_submissions(record):
    """Each entry corresponds to a submit request received by the trusted broker."""
    attempts = []
    for call, (turn, audit) in enumerate(zip(record["python_call_turns"], record["call_audit"], strict=True), 1):
        received = audit.get("scoped_submissions", [])
        if len(received) != audit["broker_operations"].count("submit"):
            raise ValueError("a broker submission is missing its parameter or timing receipt")
        attempts.extend(dict(entry, call=call, turn=turn) for entry in received)
    return attempts


@contextmanager
def observe_broker(names):
    from r3_control.self_edit import runner as outer_propose
    from r3_control.self_edit.broker import OuterBroker

    original_request, original_session = OuterBroker.request, outer_propose.open_outer_session
    current_task = None
    start, pending = None, None
    def request(broker, event):
        nonlocal pending
        action = event.get("action")
        if event["op"] == "read_parameter" or (event["op"] == "outer_begin" and action in ("forward", "rollout", "submit")):
            entry = broker.current_call()
            if entry is not None:
                entry.setdefault("broker_operations", []).append("read_parameter" if event["op"] == "read_parameter" else action)
                if event["op"] == "outer_begin":
                    pending = None
                    if action == "submit":
                        edit = event.get("edit")
                        targets = [name for name in names if isinstance(edit, dict) and name in edit]
                        pending = {"seconds_from_session_start": time.monotonic() - start, "targets": targets,
                                   "target_count": len(edit) if isinstance(edit, dict) else 0,
                                   "only_allowed_targets": bool(targets) and len(targets) == len(edit),
                                   "result": "incomplete"}
                        entry.setdefault("scoped_submissions", []).append(pending)
        if event["op"] == "outer_begin" and action in ("forward", "rollout"):
            if entry is not None:
                entry.setdefault("blocked_live_requests", []).append(action)
            return {"error": "live forward and rollout are disabled; read the archived evidence"}
        response = original_request(broker, event)
        if pending is not None:
            if isinstance(response, dict) and "error" in response:
                pending["result"] = "rejected"
                pending = None
            elif event["op"] == "outer_finish":
                reply = read(broker.public / "outer_reply.json")
                pending["result"] = "saved" if reply == "saved" else "rejected"
                pending = None
        return response
    @contextmanager
    def session(task):
        nonlocal current_task, start, pending
        current_task = task
        start, pending = time.monotonic(), None
        try:
            with original_session(task) as python:
                yield python
        finally:
            for entry in task.call_audit:
                entry.setdefault("broker_operations", [])
            current_task = None
    OuterBroker.request, outer_propose.open_outer_session = request, session
    try:
        yield lambda: current_task
    finally:
        OuterBroker.request, outer_propose.open_outer_session = original_request, original_session


@contextmanager
def proposer_session(actual_system, limit, reminder, *, finalization, active_task):
    """Run the 90-turn proposal with its final-turn reminder and early-stop submission opportunity."""
    from r3_control.self_edit import runner as outer_propose
    from r3_control.session.template import SYSTEM

    archived_session = outer_propose.run_session
    def extended(prompt, chat, python):
        reference = {"role": "system", "content": SYSTEM}
        actual = {"role": "system", "content": actual_system}
        turn, reminder_index = 0, None
        python_turns = []
        def send(messages, tools):
            nonlocal turn, reminder_index
            if messages[0] != reference:
                raise ValueError("archive supplied an unexpected proposal system message")
            sent = [actual, *messages[1:]]
            turn += 1
            if turn == limit:
                reminder_index = len(sent)
                sent.append({"role": "user", "content": reminder})
            return chat(sent, tools)
        def execute(code):
            python_turns.append(turn)
            return python(code)
        record = archived_session(prompt, send, execute, max_turns=limit)
        record["messages"][0] = actual
        if reminder_index is not None:
            record["messages"].insert(reminder_index, {"role": "user", "content": reminder})
        record.update(python_call_turns=python_turns, final_reminder_sent=reminder_index is not None)
        task = active_task()
        last_op = next((op for row in reversed(task.call_audit)
                        for op in reversed(row.get("broker_operations", []))), None)
        voluntary = record["stop"] == "stopped"
        event = dict(voluntary_stop_turn=record["turns"] if voluntary else None, candidate_at_stop=task.saved,
                     last_broker_operation_at_stop=last_op, trigger_turn=None, delivered_turn=None,
                     reply_received=False)
        record["finalization_event"] = event
        if voluntary and turn < limit and (task.saved is None or last_op != "submit"):
            from r3_control.session.control import _sent
            from r3_control.inference.client import request_seed
            original_turns = record["turns"]
            turn = original_turns + 1
            text = reminder if turn == limit else finalization["reminder"]
            record["messages"].append({"role": "user", "content": text})
            event.update(trigger_turn=original_turns, delivered_turn=turn, request_index=task.request_index,
                         request_seed=request_seed(task.seed, task.request_index))
            def send_last(messages, tools):
                return chat(_sent(record["messages"]), tools)
            # Keep the live Python closure, slot seed stream, validator and chat history.
            # The archived loop allows one model reply to run every real tool call in it.
            tail = archived_session(text, send_last, execute, max_turns=1)
            record["messages"].extend(tail["messages"][2:])
            record.update(stop=tail["stop"], detail=tail["detail"], turns=original_turns + tail["turns"],
                          final_reminder_sent=turn == limit)
            event.update(reply_received=bool(tail["turns"]), native_one_turn_stop=tail["stop"])
        return record

    outer_propose.run_session = extended
    try:
        yield
    finally:
        outer_propose.run_session = archived_session

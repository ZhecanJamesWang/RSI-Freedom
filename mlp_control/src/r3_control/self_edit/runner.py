"""Run and checkpoint an isolated failure-replay proposal on the parent model."""
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import time

from r3_control.session.control import run_session
from r3_control.session.conversation import ContextLimit
from r3_control.session.audit import flags
from r3_control.inference.client import ModelChat, ModelServerError, sampling_defaults
from r3_control.self_edit.broker import open_outer_session, public_record
from r3_control.storage import atomic_json


def transcript(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


def proposal_digest(audit):
    calls, rejections, rollouts = [], [], []
    for i, event in enumerate(audit, 1):
        rejected = event.get("rejections", {})
        if event.get("saved"):
            letter = "s"
        elif rejected:
            letter = "x"
        elif event.get("edited_rollout"):
            letter = "r"
        elif event.get("base_rollout"):
            letter = "b"
        elif event.get("forward"):
            letter = "f"
        else:
            letter = "o"
        calls.append(letter.upper() if event.get("traceback") else letter)
        rejections.extend({"call": i, "reason": reason, "count": n} for reason, n in sorted(rejected.items()))
        rollouts.extend({"call": i, **timing} for timing in event.get("rollout_seconds", []))
    return {"source": "evaluator/worker", "calls": "".join(calls), "rejections": rejections,
            "rollout_seconds": rollouts, "incomplete_calls": [n for n, e in enumerate(audit, 1) if not e["complete"]]}


def architecture(model, config, names):
    text = config.get("text_config", config)
    lines = [f"{model}. The language model has {text['num_hidden_layers']} transformer blocks, "
             f"hidden width {text['hidden_size']}, and MLP intermediate width {text['intermediate_size']}.",
             f"Full attention has {text['num_attention_heads']} query heads and "
             f"{text['num_key_value_heads']} key/value heads."]
    layer_types = text.get("layer_types", [])
    for kind in dict.fromkeys(layer_types):
        blocks = ", ".join(str(i) for i, layer in enumerate(layer_types) if layer == kind)
        lines.append(f"Block indices using {kind.replace('_', ' ')} are {blocks}.")
    if "hidden_act" in text and "vocab_size" in text:
        lines.append(f"The MLP activation is {text['hidden_act']}. The vocabulary has {text['vocab_size']} tokens.")
    return "\n".join([*lines, "Editable parameter names", *sorted(names)])


class SlotTask:
    def __init__(self, owner, parent, selected, label, directory, seed):
        self.owner, self.parent, self.label, self.directory, self.seed = owner, parent, label, directory, seed
        self.store = owner.models.store(parent)
        names = [name for name in self.store.metadata if re.fullmatch(owner.protocol.editable, name)]
        self.arch = architecture(owner.protocol.model, owner.config, names)
        self.evidence = [public_record(record) for record in selected]
        self.saved = None
        self.submitted = False
        self.rollouts = 0
        self.actions = 0
        # Each proposer reply consumes the next draw from this session seed.
        self.request_index = 0
        self.call_audit = []

    @contextmanager
    def submission(self, edit, report):
        self.actions += 1
        label = f"{self.label}-c{self.actions}"
        event = {"label": label, "operation": "submit", "report": report}
        if edit is not None:
            event["edit"] = {name: [{"shape": list(t.shape), "dtype": str(t.dtype)} for t in pair]
                             for name, pair in edit.items()}
        file = self.directory / f"call-{self.actions:04d}.json"
        start = time.monotonic()
        atomic_json(file, {**event, "state": "started"})
        try:
            yield event
        except ValueError as exc:
            event.update(state="rejected", reason=str(exc))
            raise
        except Exception as exc:
            event.update(state="failed", error=str(exc))
            raise
        else:
            event["state"] = "done"
        finally:
            event["seconds"] = time.monotonic() - start
            atomic_json(file, event)

    def submit(self, edit, report):
        self.submitted = True
        with self.submission(edit, report) as event:
            if not isinstance(report, str):
                raise ValueError("report must be text")
            if not edit:
                raise ValueError("the edit must be a non-empty dict of name -> (B, A)")
            model, reason = self.owner.models.candidate(self.parent, edit, event["label"])
            if reason is not None:
                raise ValueError(reason)
            if model is None:
                raise RuntimeError("candidate registry returned neither a model nor a rejection reason")
            event["model"] = self.saved = model
            return "saved"


class Proposals:
    def __init__(self, models, service, protocol, model_dir):
        self.models, self.service, self.protocol = models, service, protocol
        self.config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.sampling = sampling_defaults(model_dir)

    def _slot(self, path, label, identity, system, prompt, selected):
        inputs = {**identity, "system": system, "prompt": prompt}
        binding = path / "inputs.json"
        if binding.exists():
            if json.loads(binding.read_text(encoding="utf-8")) != inputs:
                raise ValueError(f"proposal inputs changed in {path.name}")
        else:
            atomic_json(binding, inputs)
        final = path / "record.json.gz"
        if final.exists():
            with gzip.open(final, "rt", encoding="utf-8") as stream:
                return json.load(stream)["candidate"]
        prior = list(path.glob("run-*"))
        for trial in prior:
            timing = trial / "timing.json"
            if timing.is_file():
                info = json.loads(timing.read_text(encoding="utf-8"))
                if info.get("state") == "running":
                    atomic_json(timing, {**info, "state": "interrupted"})
        failures = sum((trial / "server_error.json").is_file() for trial in prior)
        while failures < 3:
            serial = len(prior)
            trial = path / f"run-{serial:03d}"
            trial.mkdir()
            prior.append(trial)
            started = time.monotonic()
            meta = {"run": serial, "server_retries": failures, "started": datetime.now(timezone.utc).isoformat()}
            atomic_json(trial / "timing.json", {**meta, "state": "running"})
            task = SlotTask(self, identity["parent"], selected, f"{label}-r{serial}", trial, identity["sampling_seed"])
            replies, last_messages = [], []
            errors = []

            def chat(messages, tools):
                nonlocal last_messages
                last_messages = messages
                with self.service.lease(self.models.adapter(identity["proposer"])) as (endpoint, alias):
                    client = ModelChat(endpoint, alias, self.sampling, task.seed, request_index=task.request_index)
                    try:
                        reply = client(messages, tools)
                        task.request_index += 1
                        return reply
                    except ContextLimit:
                        errors.append(client.context_error)
                        raise
                    finally:
                        replies.extend(client.response_metadata)
            try:
                with open_outer_session(task) as python:
                    def run_python(code):
                        try:
                            return python(code)
                        finally:
                            atomic_json(trial / "call_digest.json", proposal_digest(task.call_audit))
                    record = run_session(prompt, chat, run_python)
            except ModelServerError as exc:
                failures += 1
                transcript(trial / "partial.json.gz", {"messages": last_messages, "response_metadata": replies})
                elapsed = time.monotonic() - started
                atomic_json(trial / "server_error.json", {"error": str(exc), "seconds": elapsed})
                atomic_json(trial / "timing.json", {**meta, "seconds": elapsed, "state": "server error"})
                if failures < 3:
                    recovery = exc.wait_before_retry()
                    if recovery is not None:
                        atomic_json(trial / "endpoint_recovery.json", recovery)
                continue
            elapsed = time.monotonic() - started
            stop = record["stop"]
            end = ("submitted" if task.submitted else "no submission") if stop == "stopped" else stop
            digest = proposal_digest(task.call_audit)
            record.update(identity, call_audit=task.call_audit, call_digest=digest, candidate=task.saved, run=serial, server_retries=failures, elapsed_seconds=elapsed,
                          response_metadata=replies, context_errors=errors, flags=flags(record),
                          outcome={"end": end, "valid": task.saved is not None, "submitted": task.submitted,
                                   "turns": record["turns"], "rollouts": task.rollouts})
            atomic_json(trial / "timing.json", {**meta, "seconds": elapsed, "state": "done"})
            atomic_json(path / "call_digest.json", digest)
            transcript(final, record)
            return task.saved
        raise ModelServerError(f"three model-server failures in {path}; see the saved trial errors")

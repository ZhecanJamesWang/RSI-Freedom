"""Run one failure-replay proposal against a locally served parent model."""
from contextlib import contextmanager
from dataclasses import replace
import gzip
import json
from pathlib import Path

from filelock import FileLock

from r3_control.config import CONFIG_DIR, WEIGHTBENCH_CASES
from r3_control.evaluation.cases import case_key, load_cases
from r3_control.session.protocol import PROTOCOL
from r3_control.session.template import SYSTEM
from r3_control.inference.client import sampling_seed
from r3_control.self_edit.evidence import failed
from r3_control.self_edit.runner import Proposals
from r3_control.self_edit.replay import (
    EndpointModels, endpoint_binding, observe_broker, parameter_submissions,
    proposer_session, slot_inputs,
)


def _config(name):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


class _ParentEndpoint:
    def __init__(self, endpoint, alias, adapter):
        self.endpoint, self.alias, self.adapter = endpoint, alias, adapter

    @contextmanager
    def lease(self, adapter):
        if adapter != self.adapter:
            raise ValueError("the preloaded endpoint belongs to a different parent")
        yield self.endpoint, self.alias


def propose(*, model_dir, run_root, models, parent, generation, replica_index, records,
            indices, summary, source, endpoint=None, served_model=None, service=None,
            policy=None, fixed_cases=None):
    """Write one native record and return the saved candidate and audited submissions.

    Pass the selected native failed records, their indices in the full failure list,
    and that list's summary. The caller owns the shared Models registry and binds
    its parent to the actual serving alias. Use separate processes for concurrent
    proposals, since the native replay controller installs per-session hooks.
    """
    if type(generation) is not int or generation < 1 or type(replica_index) is not int or replica_index < 1:
        raise ValueError("generation and replica_index must be positive integers")
    if not isinstance(source, str) or not source:
        raise ValueError("expected a source identifier for the parent's scored records")
    indices = list(indices)
    records = [{**record, "instance": list(record["instance"])} for record in records]
    selection = load_cases(WEIGHTBENCH_CASES) if fixed_cases is None else [case_key(case) for case in fixed_cases]
    allowed = set(selection)
    if not selection or len(allowed) != len(selection):
        raise ValueError("expected a nonempty selection of unique WeightBench control cases")
    count = summary["n"]
    if (type(count) is not int or not 1 <= count <= len(selection) or len(records) != min(4, count)
            or len(records) != len(indices) or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < count for i in indices)):
        raise ValueError("expected the selected native failure records and their original indices")
    cases = [case_key(record["instance"]) for record in records]
    aliases = {record["model"] for record in records}
    if (len(set(cases)) != len(cases) or not allowed.issuperset(cases)
            or len(aliases) != 1 or any(not failed(record["outcome"]) or record["repeat"] != 0
                or record["sampling_seed"] != sampling_seed(case, 0)
                or record["messages"][0] != {"role": "system", "content": SYSTEM}
                or record["messages"][1]["role"] != "user"
                or any(reply.get("served_model", record["model"]) != record["model"]
                       for reply in record.get("response_metadata", []))
                for case, record in zip(cases, records, strict=True))):
        raise ValueError("evidence must be distinct failed native sessions for the same parent on the WeightBench selection")
    alias, = aliases
    if service is None:
        if not endpoint or served_model != alias:
            raise ValueError("the supplied endpoint alias must match the scored parent")
        service = _ParentEndpoint(endpoint, served_model, models.adapter(parent))
    elif endpoint is not None or served_model is not None:
        raise ValueError("supply a single parent serving interface")

    policy = _config("proposal.json") if policy is None else policy
    model_dir, run_root = Path(model_dir), Path(run_root)
    protocol = replace(PROTOCOL, outer_rollouts=0)
    names = policy["editable_parameters"]
    scoped = EndpointModels(models, names)
    proposer = Proposals(scoped, service, protocol, model_dir)
    identity, prompt, selected = slot_inputs(
        protocol, records, source, proposer.sampling, generation, parent=parent, indices=indices, summary=summary,
        case_count=len(selection),
    )
    limit = policy["outer_max_turns"]
    submit_policy = policy["submission_prompt"]
    system = SYSTEM.replace("You have 30 turns,", "You have 90 turns,")
    if limit != 90 or system == SYSTEM:
        raise ValueError("unexpected inner/outer turn budget")
    system += "\n\n" + submit_policy["instruction"]
    namespace = ("outer_r18", parent, protocol.seed, generation)
    seed = sampling_seed(namespace, replica_index)
    identity.update(sampling_seed=seed, replica_index=replica_index, fixed_cases=[list(case) for case in sorted(allowed)],
                    turn_limit=limit, submission_prompt=submit_policy, finalization=policy["finalization"])
    identity, prompt = endpoint_binding(names, model_dir, models, identity, prompt, protocol)
    run_root.mkdir(parents=True, exist_ok=True)
    native = run_root / "record.json.gz"
    with FileLock(str(run_root / "proposal.lock"), timeout=0):
        with observe_broker(names) as active_task, proposer_session(
            system, limit, submit_policy["final_turn_reminder"],
            finalization=policy["finalization"], active_task=active_task,
        ):
            candidate = proposer._slot(run_root, f"g{generation}-r{replica_index}-s0", identity, system, prompt, selected)
        with gzip.open(native, "rt", encoding="utf-8") as stream:
            record = json.load(stream)
    outcome = record["outcome"]
    if (any(record.get(k) != v for k, v in identity.items()) or record["candidate"] != candidate
            or record["messages"][:2] != [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            or bool(candidate) != outcome["valid"] or outcome["rollouts"] != 0
            or any(reply.get("served_model", alias) != alias for reply in record["response_metadata"])):
        raise ValueError("the completed proposal differs from its frozen inputs or replay policy")
    submissions = parameter_submissions(record)
    if bool(candidate) != any(s["result"] == "saved" and s["only_allowed_targets"] for s in submissions):
        raise ValueError("the saved proposal differs from its native submission receipts")
    return {"candidate": candidate, "outcome": outcome, "submissions": submissions,
            "native_record": str(native.resolve()), "sampling_seed": seed}

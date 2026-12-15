"""Prepare or resume the complete 6-session coding baseline."""

from r3_coding.storage import atomic_json, read_json

from r3_coding.evaluation import runner as workflow
from r3_coding.evaluation.tasks import task


def ready_tasks(study):
    if (study.run / workflow.METRICS).is_file():
        gate = read_json(study.run / workflow.GATE)
        if gate["binding"] != study.binding:
            raise ValueError("The saved baseline uses different input data")
        return ("passed" if gate["gate"]["passed"] else "no_go"), []
    if (study.run / "output/split_error.json").is_file():
        return "data_shortage", []

    for target in study.scoring_targets():
        ready = workflow.preflight_receipt(target)
        if not (study.run / ready).is_file():
            return "preflight", [task(f"preflight-{target}", "preflight", ready, target)]
        if read_json(study.run / ready)["binding"] != study.binding:
            raise ValueError("Preflight used different inputs")

    pending = []
    for target, benchmark, shard, _ in study.shards():
        receipt = workflow.baseline_receipt(target, benchmark, shard)
        if not (study.run / receipt).is_file():
            pending.append(task(f"baseline-{target}-{benchmark}-{shard}", "baseline",
                                receipt, target, benchmark, shard))
    if pending:
        return "target_baseline", pending

    try:
        workflow.freeze(study)
    except ValueError as error:
        atomic_json(study.run / "output/split_error.json", {"binding": study.binding, "error": str(error)})
        return "data_shortage", []
    pending = []
    for target, benchmark in study.instance_keys():
        for seed in study.editor_seeds():
            receipt = workflow.session_receipt("base", target, benchmark, seed)
            if not (study.run / receipt).is_file():
                pending.append(task(f"base-{target}-{benchmark}-{seed}", "session",
                                    receipt, "base", target, benchmark, seed))
    if pending:
        return "e0_gate", pending

    summary = workflow.gate(study)
    workflow.publish_baseline(study, summary)
    return ("passed" if summary["passed"] else "no_go"), []


def perform(study, item):
    if item.stage == "preflight":
        workflow.preflight(study, *item.args)
    elif item.stage == "baseline":
        workflow.baseline_shard(study, *item.args)
    elif item.stage == "session":
        workflow.score_session(study, *item.args)
    else:
        raise ValueError(f"Unknown baseline stage: {item.stage}")

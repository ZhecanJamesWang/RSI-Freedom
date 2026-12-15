"""Evolve the Qwen editor under frozen paired MBPP selection."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from r3_coding.storage import atomic_json, read_json

from . import paired_selection as selection
from r3_coding.evaluation import runner as workflow
from r3_coding.evaluation.scoring import WEIGHTBENCH_PROFILE, validate_repair_score
from r3_coding.self_edit.guidance import MAX_WAVES, PROMOTION_RULE, TARGET_GENERATION, search_policy
from r3_coding.self_edit.propose import CODING_BENCHMARKS, CODING_OUTER_LAYERS, coding_outer_layers
from r3_coding.evaluation.tasks import task


LINEAGE = Path("output/lineage.json")
INPUT = Path("output/baseline_input.json")
CYCLE_INPUT = Path("cycle_input.json")
INDEX = Path("index.json")
SELECTION = Path("output/selection-frozen.json")
CODING_SEED_ROOT = 2026120319
QUICK_CHILDREN = 3


def coding_study(study):
    config = study.config
    if ((config.get("e0_profile"), config.get("e0_gate_profile")) != (WEIGHTBENCH_PROFILE, "lean")
            or (config.get("target_evaluation"), config.get("target_batch_size")) not in {("serial", 1), ("continuous", 8)}
            or study.scoring_targets() != ("qwen35-2b",) or tuple(study.benchmarks) != CODING_BENCHMARKS
            or len(study.editor_seeds()) != 6):
        raise ValueError("The coding cycle requires the frozen six-seed MBPP E0 study")
    selected = {**config, "coding_only": True,
                "replays_per_benchmark": 1, "outer_layers": CODING_OUTER_LAYERS}
    return replace(study, config=selected)


def baseline_path(run, name):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("The baseline must name a sibling run directory")
    source = run.parent / name
    if source == run or not source.is_dir() or source.resolve(strict=True) != source:
        raise ValueError("The baseline must be a different sibling run directory")
    return source


def _cycle_input(baseline):
    return {"baseline": baseline, "quick": True, "coding_only": True, "seed_root": CODING_SEED_ROOT,
            "target_generation": TARGET_GENERATION, "replays_per_benchmark": 1,
            "outer_layers": list(CODING_OUTER_LAYERS), "coding_policy": search_policy()}


def bind(run, baseline):
    if baseline_path(run, baseline.name) != baseline:
        raise ValueError("The experiment and baseline must share one project directory")
    workflow.snapshot_files(run / CYCLE_INPUT, _cycle_input(baseline.name))


def cycle_inputs(run):
    stored = read_json(run / CYCLE_INPUT)
    baseline_path(run, stored["baseline"])
    expected = _cycle_input(stored["baseline"])
    if (stored != expected or any(type(stored[key]) is not type(value) for key, value in expected.items())
            or coding_outer_layers(stored["outer_layers"]) != CODING_OUTER_LAYERS):
        raise ValueError("Invalid frozen coding experiment settings")
    return expected


def fixed_pairs(study):
    return [(f"{target}/{benchmark}", seed) for target, benchmark in study.instance_keys()
            for seed in study.editor_seeds()]


def fixed_pair_dimensions(study):
    return {"instances": len(study.instance_keys()), "repeats": len(study.editor_seeds())}


def import_baseline(study, name):
    source = baseline_path(study.run, name)
    if not (source / workflow.METRICS).is_file():
        raise ValueError("The baseline must have completed its 6-session coding evaluation")
    gate_file = source / workflow.GATE
    gate = read_json(gate_file)
    if gate["binding"] != study.binding:
        raise ValueError("The E0 gate used different data or settings")
    summary = verified_baseline_gate(study, gate, read_json(source / workflow.METRICS))
    if not summary["passed"]:
        return "no_go"
    source_input = {"source": name, "binding": study.binding, "gate_sha256": workflow.digest(gate_file),
                    "gate": summary}
    if (study.run / INPUT).is_file():
        if read_json(study.run / INPUT) != source_input:
            raise ValueError("The cycle's E0 source has changed")
        return "ready"

    raw_scores = workflow.baseline_scores(replace(study, run=source))
    if raw_scores != gate["sessions"]:
        raise ValueError("The E0 session receipts differ from the frozen gate")
    to_copy = {workflow.FROZEN: read_json(source / workflow.FROZEN)}
    for row in raw_scores:
        instance, seed = pair(row)
        target, benchmark = instance.split("/")
        path = workflow.session_receipt("base", target, benchmark, seed)
        trace = Path(row["trajectory"])
        raw = trace.parent.parent / "scoring_private.json"
        to_copy.update({path: row, trace: read_json(source / trace), raw: read_json(source / raw)})
    for path, content in to_copy.items():
        workflow.snapshot_files(study.run / path, content)
    workflow.snapshot_files(study.run / INPUT, source_input)
    return "ready"


def _score_summary(rows):
    valid = [row for row in rows if row["valid_submission"]]
    low = sum(row["Deg"] <= 0.10 for row in valid)
    return {"sessions": len(rows), "valid_submissions": len(valid), "valid_rate": len(valid) / len(rows),
            "low_degradation": low, "low_deg_among_valid": low / len(valid) if valid else 0.0,
            "mean_R": fmean(row["R"] for row in rows)}


def verified_baseline_gate(study, gate, metrics):
    pairs = fixed_pairs(study)
    sessions = gate["sessions"]
    if (study.config.get("e0_profile") != WEIGHTBENCH_PROFILE
            or len(sessions) != 6 or sorted(map(pair, sessions)) != sorted(pairs)):
        raise ValueError("The coding cycle requires all 6 frozen WeightBench pairs")
    for row in sessions:
        target, _ = row["instance"].split("/")
        if row["binding"] != study.binding or row["editor"] != "base":
            raise ValueError("An E0 score belongs to a different run")
        validate_repair_score(row, study.config["targets"][target]["rank"])
    summary = workflow.gate_summary(study, sessions)
    if summary != gate["gate"] or metrics != {**summary, "passed": int(summary["passed"])}:
        raise ValueError("The baseline gate or metrics differ from the bound WeightBench scores")
    return summary


def pair(row):
    return row["instance"], row["seed"]


def scores(study, label, pairs):
    result = []
    for instance, seed in pairs:
        target, benchmark = instance.split("/")
        row = read_json(study.run / workflow.session_receipt(label, target, benchmark, seed))
        if (row["binding"] != study.binding or row["editor"] != label or pair(row) != (instance, seed)
                or row.get("scoring_profile") != study.config.get("e0_profile")):
            raise ValueError(f"the recorded score for {label} does not match its requested pair")
        validate_repair_score(row, study.config["targets"][target]["rank"])
        result.append(row)
    return result


def session_tasks(study, labels, pairs, *, stage="session"):
    tasks = []
    for instance, seed in pairs:
        target, benchmark = instance.split("/")
        for label in labels:
            file = workflow.session_receipt(label, target, benchmark, seed)
            if not (study.run / file).is_file():
                tasks.append(task(f"{stage}-{label}-{target}-{benchmark}-{seed}", stage, file,
                                        label, target, benchmark, seed))
    return tasks


def proposal_file(wave, index):
    return Path("output/waves") / str(wave) / "proposals" / str(index) / "result.json"


def _check_replay_receipt(study, row):
    expected = study.config["replays_per_benchmark"]
    total = expected * len(CODING_BENCHMARKS)
    replay_pairs = row.get("replay_pairs")
    count = row.get("replays_per_benchmark")
    if (type(count) is not int or count != expected or type(replay_pairs) is not list or len(replay_pairs) != total
            or any(type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not int
                   for pair in replay_pairs)):
        raise ValueError(f"Expected {total} diagnostic replays in the proposal receipt")
    pairs = {tuple(pair) for pair in replay_pairs}
    fixed = set(fixed_pairs(study))
    if (len(pairs) != total or not pairs <= fixed
            or Counter(instance for instance, _ in pairs) != {instance: expected for instance, _ in fixed}):
        description = "one frozen diagnostic" if expected == 1 else "two distinct frozen diagnostics"
        raise ValueError(f"Expected {description} per coding benchmark")


def proposal_tasks(study, state):
    receipts = []
    pending = []
    seeds = selection.proposal_seeds(state, count=study.config["outer"]["proposal_wave"])
    layers = study.config.get("outer_layers")
    for index, seed in enumerate(seeds, start=1):
        file = proposal_file(state["wave"], index)
        if (study.run / file).is_file():
            row = read_json(study.run / file)
            if (row["parent"], row["seed"], row["proposal_index"]) != (state["parent"], seed, index):
                raise ValueError("an outer proposal belongs to an unrelated election")
            if study.config.get("coding_only") and row.get("benchmarks") != list(CODING_BENCHMARKS):
                raise ValueError("The proposal used evidence outside the coding-only benchmarks")
            if "replays_per_benchmark" in study.config:
                _check_replay_receipt(study, row)
            if layers is not None or "outer_layers" in row:
                if layers is None or coding_outer_layers(row.get("outer_layers")) != layers:
                    raise ValueError("The proposal used a different pinned outer layer set")
            receipts.append(row)
        else:
            pending.append(task(f"propose-{state['wave']}-{index}", "propose", file,
                                      state["wave"], index, seed, state["parent"]))
    return receipts, pending


def lineage(study, inputs):
    path = study.run / LINEAGE
    fixed = [list(key) for key in sorted(fixed_pairs(study))]
    layers = inputs["outer_layers"]
    if path.is_file():
        record = read_json(path)
        state = record["state"]
        if (record["binding"] != study.binding or record["inputs"] != inputs
                or state["fixed_pairs"] != fixed or state["seed"] != CODING_SEED_ROOT
                or state["outer_layers"] != layers or state["target_promotions"] != TARGET_GENERATION
                or state["quick"] is not True or len(record["elections"]) != state["wave"]
                or state["wave"] > MAX_WAVES or state["done"] != (state["generation"] == TARGET_GENERATION)):
            raise ValueError("The lineage uses different frozen experiment inputs")
        return record
    state = selection.new_state("base", seed=CODING_SEED_ROOT, fixed_pairs=fixed,
                                target_promotions=TARGET_GENERATION, quick=True)
    state.update(coding_only=True, outer_layers=layers)
    record = {"binding": study.binding, "inputs": inputs, "state": state, "elections": []}
    atomic_json(path, record)
    return record


def quick_proposal_admission(study, state, receipts, options):
    path = study.run / "output/waves" / str(state["wave"]) / "admission.json"
    children = selection.select_children(state, receipts, **options)
    if path.is_file():
        admission = read_json(path)
        by_index = {row["proposal_index"]: row for row in receipts}
        selected = admission["proposals"]
        if (admission["parent"] != state["parent"] or len(selected) != QUICK_CHILDREN
                or any(by_index.get(row["proposal_index"]) != row for row in selected)
                or selection.select_children(state, selected, **options) != selected):
            raise ValueError("The frozen quick-cycle proposals changed")
        return selected
    if len(children) == QUICK_CHILDREN:
        workflow.snapshot_files(path, {"parent": state["parent"], "proposals": children})
    return children


def correct_count(row, split):
    """Recover the answer count from Rec and Deg, including the no-submission fallback."""
    nf, nn = len(split["fail"]), len(split["nom"])
    if not row["submitted_patch"]:
        return nn
    recovered, lost = row["Rec"] * nf, row["Deg"] * nn
    if abs(recovered - round(recovered)) >= 1e-9 or abs(lost - round(lost)) >= 1e-9:
        raise ValueError("Recovery or degradation is inconsistent with the frozen split sizes")
    return nn + round(recovered) - round(lost)


def report_correct_counts(election, parent_rows, child_rows, split):
    # Only paired R participates in selection. Correct counts are secondary diagnostics.
    if "fixed_scores" not in election:
        return election
    parent_count = fmean(correct_count(row, split) for row in parent_rows)
    child_counts = {name: fmean(correct_count(row, split) for row in rows) for name, rows in child_rows.items()}
    result = {**election, "promotion_rule": PROMOTION_RULE, "parent_mean_correct": parent_count,
              "candidate_mean_correct": child_counts, "selection_count": len(split["fail"]) + len(split["nom"]),
              "correct_counts_are_secondary": True}
    if election.get("winner"):
        result["mean_correct_gain"] = child_counts[election["winner"]] - parent_count
    return result


def candidate_selection(study, current):
    state = current["state"]
    pairs = fixed_pairs(study)
    receipts, pending = proposal_tasks(study, state)
    options = {"wave_size": study.config["outer"]["proposal_wave"], "required_children": QUICK_CHILDREN}
    selected = quick_proposal_admission(study, state, receipts, options)
    sufficient = len(selected) == QUICK_CHILDREN
    if not sufficient and pending:
        return "propose", pending[:1]

    children = [row["candidate"] for row in selected]
    if sufficient:
        tasks = session_tasks(study, [state["parent"], *children], pairs)
        if tasks:
            return "fixed_selection", tasks
    parent_rows = scores(study, state["parent"], pairs)
    child_rows = {child: scores(study, child, pairs) for child in children} if sufficient else {}
    election = selection.select_candidate(state, selected if sufficient else receipts, parent_rows, child_rows,
                                          pairs, **options, **fixed_pair_dimensions(study))
    frozen = read_json(study.run / workflow.FROZEN)
    if frozen["binding"] != study.binding:
        raise ValueError("The coding election uses a different development split")
    election = report_correct_counts(election, parent_rows, child_rows, frozen["instances"]["qwen35-2b/mbpp"])
    updated = selection.close_attempt(state, election)
    entry = {**election, **updated["last_election"], "generation_before": state["generation"],
             "generation_after": updated["generation"], "proposals": len(receipts),
             "valid_proposals": sum(row["eligible"] for row in receipts),
             "attempt": state["attempt"], "replay_policy": replay_policy(state),
             "replays_per_benchmark": 1, "outer_layers": list(study.config["outer_layers"])}
    atomic_json(study.run / LINEAGE, {**current, "state": updated, "elections": [*current["elections"], entry]})
    return "advance", []


def replay_policy(state):
    return "bottom_half" if state["attempt"] > 3 else "lowest"


def frozen_selection(study, record):
    state = record["state"]
    if not state["done"] and state["wave"] < MAX_WAVES:
        raise ValueError("Finish development selection before evaluating the test panels")
    return {"parent": state["parent"], "generation": state["generation"], "waves": state["wave"],
            "lineage_sha256": workflow.digest(study.run / LINEAGE), "coding_policy": search_policy()}


def publish_index(study, record):
    state = record["state"]
    accepted = ["base", *(row["winner"] for row in record["elections"] if row["reason"] == "promoted")]
    selection_record = frozen_selection(study, record)
    if len(accepted) != state["generation"] + 1 or accepted[-1] != state["parent"]:
        raise ValueError("The final editor does not match the recorded promotions")
    pairs = fixed_pairs(study)
    generations = {}
    for index, label in enumerate(accepted):
        rows = scores(study, label, pairs)
        by_benchmark = {benchmark: _score_summary([row for row in rows if row["instance"].endswith(f"/{benchmark}")])
                        for benchmark in study.benchmarks}
        generations[f"E{index}"] = {"editor": label, **_score_summary(rows), "by_benchmark": by_benchmark}
    workflow.snapshot_files(study.run / INDEX,
                            {"binding": study.binding, "fixed_pairs": state["fixed_pairs"],
                             "lineage": LINEAGE.as_posix(), "generations": generations})
    metrics = {f"{label}_mean_R": row["mean_R"] for label, row in generations.items()}
    workflow.snapshot_files(study.run / workflow.METRICS, {"generations": state["generation"], **metrics})
    workflow.snapshot_files(study.run / SELECTION, selection_record)


def workflow_tasks(study):
    inputs = cycle_inputs(study.run)
    scoped = coding_study(study)
    phase = import_baseline(study, inputs["baseline"])
    if phase != "ready":
        return phase, []
    record = lineage(scoped, inputs)
    if record["state"]["done"] or record["state"]["wave"] >= MAX_WAVES:
        publish_index(scoped, record)
        return "done", []
    if (study.run / SELECTION).exists():
        raise ValueError("Cannot resume development after selection was frozen")
    return candidate_selection(scoped, record)


def perform(study, item):
    from r3_coding.self_edit.models import Models
    from r3_coding.self_edit.propose import generate

    scoped = coding_study(study)
    state = lineage(scoped, cycle_inputs(study.run))["state"]
    models = Models(Path(scoped.editor()["model_path"]), study.run / "output/models")
    if item.stage == "propose":
        wave, index, seed, parent = item.args
        if wave != state["wave"] or parent != state["parent"]:
            raise ValueError("The proposal has a stale parent")
        evidence = scores(scoped, parent, fixed_pairs(scoped))
        generate(scoped, evidence, parent, (study.run / proposal_file(wave, index)).parent, seed=seed, index=index,
                 replay_policy=replay_policy(state), quick=True)
    elif item.stage == "session":
        label, target, benchmark, seed = item.args
        workflow.score_session(scoped, label, target, benchmark, seed, models.adapter(label))
    else:
        raise ValueError(f"Unknown coding stage: {item.stage}")

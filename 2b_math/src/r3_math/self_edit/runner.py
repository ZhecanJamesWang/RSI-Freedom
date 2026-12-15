"""Evolve the Qwen editor under frozen paired GSM8K and MATH selection."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from r3_math.storage import atomic_json, read_json

from . import paired_selection as selection
from r3_math.evaluation import runner as workflow
from r3_math.evaluation.scoring import WEIGHTBENCH_PROFILE, validate_repair_score
from r3_math.self_edit.propose import MATH_EXPANDED_OUTER_LAYERS, math_outer_layers
from r3_math.evaluation.tasks import task


LINEAGE = Path("output/lineage.json")
INPUT = Path("output/baseline_input.json")
CYCLE_INPUT = Path("cycle_input.json")
INDEX = Path("index.json")
MATH_BENCHMARKS = ("gsm8k", "math")
MATH_SEED_ROOT = 2026120319
TARGET_GENERATION = 4
QUICK_CHILDREN = 3


def math_study(study):
    config = study.config
    if ((config.get("e0_profile"), config.get("e0_gate_profile"), config.get("target_evaluation"),
         config.get("target_batch_size")) != (WEIGHTBENCH_PROFILE, "lean", workflow.STATIC_EVALUATOR, 64)
            or study.scoring_targets() != ("qwen35-2b",) or tuple(study.benchmarks) != MATH_BENCHMARKS
            or len(study.editor_seeds()) != 6):
        raise ValueError("The math cycle requires a batch-64 2B E0 study")
    selected = {**config, "math_only": True,
                "replays_per_benchmark": 1, "outer_layers": MATH_EXPANDED_OUTER_LAYERS}
    return replace(study, config=selected)


def baseline_path(run, name):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("The baseline must name a sibling run directory")
    source = run.parent / name
    if source == run or not source.is_dir() or source.resolve(strict=True) != source:
        raise ValueError("The baseline must be a different sibling run directory")
    return source


def _cycle_input(baseline):
    return {"baseline": baseline, "quick": True, "math_only": True, "seed_root": MATH_SEED_ROOT,
            "target_generation": TARGET_GENERATION, "replays_per_benchmark": 1,
            "outer_layers": list(MATH_EXPANDED_OUTER_LAYERS)}


def bind(run, baseline):
    if baseline_path(run, baseline.name) != baseline:
        raise ValueError("The experiment and baseline must share one project directory")
    workflow.snapshot_files(run / CYCLE_INPUT, _cycle_input(baseline.name))


def cycle_inputs(run):
    stored = read_json(run / CYCLE_INPUT)
    baseline_path(run, stored["baseline"])
    expected = _cycle_input(stored["baseline"])
    if (stored != expected or any(type(stored[key]) is not type(value) for key, value in expected.items())
            or math_outer_layers(stored["outer_layers"]) != MATH_EXPANDED_OUTER_LAYERS):
        raise ValueError("Invalid frozen math experiment settings")
    return expected


def fixed_pairs(study):
    return [(f"{target}/{benchmark}", seed) for target, benchmark in study.instance_keys()
            for seed in study.editor_seeds()]


def fixed_pair_dimensions(study):
    return {"instances": len(study.instance_keys()), "repeats": len(study.editor_seeds())}


def import_baseline(study, name):
    source = baseline_path(study.run, name)
    if not (source / workflow.METRICS).is_file():
        raise ValueError("The baseline must have completed its 12-session math evaluation")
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
            or len(sessions) != 12 or sorted(map(pair, sessions)) != sorted(pairs)):
        raise ValueError("The math cycle requires all 12 frozen WeightBench pairs")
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
    total = expected * len(MATH_BENCHMARKS)
    replay_pairs = row.get("replay_pairs")
    count = row.get("replays_per_benchmark")
    if (type(count) is not int or count != expected or type(replay_pairs) is not list or len(replay_pairs) != total
            or any(type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not int
                   for pair in replay_pairs)):
        number = "two" if expected == 1 else "four"
        raise ValueError(f"Expected {number} diagnostic replays in the proposal receipt")
    pairs = {tuple(pair) for pair in replay_pairs}
    fixed = set(fixed_pairs(study))
    if (len(pairs) != total or not pairs <= fixed
            or Counter(instance for instance, _ in pairs) != {instance: expected for instance, _ in fixed}):
        description = "one frozen diagnostic" if expected == 1 else "two distinct frozen diagnostics"
        raise ValueError(f"Expected {description} per math benchmark")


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
            if study.config.get("math_only") and row.get("benchmarks") != list(MATH_BENCHMARKS):
                raise ValueError("The proposal used evidence outside the math-only benchmarks")
            if "replays_per_benchmark" in study.config:
                _check_replay_receipt(study, row)
            if layers is not None or "outer_layers" in row:
                if layers is None or math_outer_layers(row.get("outer_layers")) != layers:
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
                or state["fixed_pairs"] != fixed or state["seed"] != MATH_SEED_ROOT
                or state["outer_layers"] != layers or state["target_promotions"] != TARGET_GENERATION
                or state["quick"] is not True or len(record["elections"]) != state["wave"]):
            raise ValueError("The lineage uses different frozen experiment inputs")
        return record
    state = selection.new_state("base", seed=MATH_SEED_ROOT, fixed_pairs=fixed,
                                target_promotions=TARGET_GENERATION, quick=True)
    state.update(math_only=True, outer_layers=layers)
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


def publish_index(study, record):
    state = record["state"]
    accepted = ["base", *(row["winner"] for row in record["elections"] if row["reason"] == "promoted")]
    if len(accepted) != TARGET_GENERATION + 1 or accepted[-1] != state["parent"]:
        raise ValueError("The accepted E4 does not match the recorded promotions")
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
    workflow.snapshot_files(study.run / workflow.METRICS, {"generations": TARGET_GENERATION, **metrics})


def workflow_tasks(study):
    inputs = cycle_inputs(study.run)
    scoped = math_study(study)
    phase = import_baseline(study, inputs["baseline"])
    if phase != "ready":
        return phase, []
    record = lineage(scoped, inputs)
    if record["state"]["done"]:
        publish_index(scoped, record)
        return "done", []
    return candidate_selection(scoped, record)


def perform(study, item):
    from r3_math.self_edit.models import Models
    from r3_math.self_edit.propose import generate

    scoped = math_study(study)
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
        raise ValueError(f"Unknown math stage: {item.stage}")

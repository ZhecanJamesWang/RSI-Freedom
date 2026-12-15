"""Evolve the Qwen3.8-27B editor under paired WeightBench v3 selection."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import re
from statistics import fmean

from r3.storage import atomic_json, read_json

from . import paired_selection as selection
from r3.evaluation import runner as workflow
from r3.evaluation.scoring import WEIGHTBENCH_PROFILE
from r3.self_edit.propose import DEFAULT_OUTER_LAYERS, outer_layers as validate_outer_layers
from r3.evaluation.tasks import task


LINEAGE = Path("output/lineage.json")
INPUT = Path("output/baseline_input.json")
CYCLE_INPUT = Path("cycle_input.json")
INDEX = Path("index.json")
DEFAULT_SEED_ROOT = 2026120901
DEFAULT_TARGET_GENERATION = 4
DEFAULT_REQUIRED_CHILDREN = 3
DEFAULT_MAX_WAVES = selection.MAX_WAVES
DEFAULT_MAX_ATTEMPTS_PER_GENERATION = selection.MAX_ATTEMPTS_PER_GENERATION


def scoped_study(study):
    config = study.config
    if (config.get("e0_profile") != WEIGHTBENCH_PROFILE
            or config.get("target_evaluation") != workflow.STATIC_EVALUATOR
            or config.get("target_batch_size") not in (32, 64)
            or not study.scoring_targets()
            or not study.benchmarks
            or not study.editor_seeds()):
        raise ValueError("The R^3 cycle requires a static-batch WeightBench v3 E0 study")
    layers = validate_outer_layers(config.get("outer_layers", DEFAULT_OUTER_LAYERS))
    selected = {
        **config,
        "replays_per_benchmark": config.get("replays_per_benchmark", 1),
        "outer_layers": layers,
    }
    return replace(study, config=selected)


def baseline_path(run, name):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("The baseline must name a sibling run directory")
    source = run.parent / name
    if source == run or not source.is_dir() or source.resolve(strict=True) != source:
        raise ValueError("The baseline must be a different sibling run directory")
    return source


def _cycle_input(study, baseline):
    outer = study.config["outer"]
    return {
        "baseline": baseline,
        "quick": True,
        "benchmarks": list(study.benchmarks),
        "seed_root": int(study.config.get("seed_root", DEFAULT_SEED_ROOT)),
        "target_generation": int(outer.get("target_generation", DEFAULT_TARGET_GENERATION)),
        "max_waves": int(outer.get("max_waves", DEFAULT_MAX_WAVES)),
        "max_attempts_per_generation": int(outer.get("max_attempts_per_generation", DEFAULT_MAX_ATTEMPTS_PER_GENERATION)),
        "required_children": int(outer.get("required_children", DEFAULT_REQUIRED_CHILDREN)),
        "replays_per_benchmark": int(study.config.get("replays_per_benchmark", 1)),
        "outer_layers": list(validate_outer_layers(study.config.get("outer_layers", DEFAULT_OUTER_LAYERS))),
    }


def bind(run, baseline, study=None):
    if baseline_path(run, baseline.name) != baseline:
        raise ValueError("The experiment and baseline must share one project directory")
    if study is None:
        study = workflow.study_from_run(run)
    workflow.snapshot_files(run / CYCLE_INPUT, _cycle_input(study, baseline.name))


def cycle_inputs(run, study=None):
    stored = read_json(run / CYCLE_INPUT)
    baseline_path(run, stored["baseline"])
    if study is None:
        study = workflow.study_from_run(run)
    expected = _cycle_input(study, stored["baseline"])
    if (stored != expected or any(type(stored[key]) is not type(value) for key, value in expected.items())
            or validate_outer_layers(stored["outer_layers"]) != tuple(expected["outer_layers"])):
        raise ValueError("Invalid frozen R^3 cycle settings")
    return expected


def _session_pairs(study, seeds):
    return [(f"{target}/{benchmark}", seed) for target, benchmark in study.instance_keys()
            for seed in seeds]


def fixed_pairs(study):
    return _session_pairs(study, study.editor_seeds())


def fixed_pair_dimensions(study):
    return {"instances": len(study.instance_keys()), "repeats": len(study.editor_seeds())}


def evolution_seeds(study, record):
    """Read every reserved selection seed, preserving the baseline seed order."""
    seeds = dict.fromkeys(study.editor_seeds())
    for entry in (record, *record.get("elections", ()), record.get("state", {})):
        seeds.update(dict.fromkeys(seed for _, seed in entry.get("fixed_pairs", ())))
    return list(seeds)


def import_baseline(study, name):
    source = baseline_path(study.run, name)
    if not (source / workflow.METRICS).is_file():
        raise ValueError("The baseline must have completed its paired E0 evaluation")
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
        submitted = trace.parent / "submitted.safetensors"
        if (source / submitted).is_file() and not (study.run / submitted).is_file():
            (study.run / submitted).parent.mkdir(parents=True, exist_ok=True)
            (study.run / submitted).write_bytes((source / submitted).read_bytes())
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
            or len(sessions) != len(pairs) or sorted(map(pair, sessions)) != sorted(pairs)):
        raise ValueError(f"The R^3 cycle requires all {len(pairs)} frozen WeightBench pairs")
    for row in sessions:
        target, _ = row["instance"].split("/")
        if (row["binding"] != study.binding or row["editor"] != "base"
                or "editor_adapter_identity" not in row or row["editor_adapter_identity"] is not None):
            raise ValueError("An E0 score belongs to a different run or non-base weights")
        workflow.validate_session_score(study, target, row)
    summary = workflow.gate_summary(study, sessions)
    if summary != gate["gate"] or metrics != {**summary, "passed": int(summary["passed"])}:
        raise ValueError("The baseline gate or metrics differ from the bound WeightBench scores")
    return summary


def pair(row):
    return row["instance"], row["seed"]


def _expected_adapter_identity(study, label):
    if label == "base":
        return None
    if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("invalid model identifier")
    adapter = study.run / "output/models" / label / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"missing model adapter: {label}")
    return workflow.adapter_identity(adapter)


def scores(study, label, pairs):
    expected_adapter = _expected_adapter_identity(study, label)
    result = []
    for instance, seed in pairs:
        target, benchmark = instance.split("/")
        row = read_json(study.run / workflow.session_receipt(label, target, benchmark, seed))
        if (row["binding"] != study.binding or row["editor"] != label or pair(row) != (instance, seed)
                or "editor_adapter_identity" not in row or row["editor_adapter_identity"] != expected_adapter
                or row.get("scoring_profile") != study.config.get("e0_profile")):
            raise ValueError(f"the recorded score for {label} does not match its requested pair or weights")
        workflow.validate_session_score(study, target, row)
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
    expected = study.config.get("replays_per_benchmark", 1)
    total = expected * len(study.benchmarks)
    replay_pairs = row.get("replay_pairs")
    count = row.get("replays_per_benchmark")
    if (type(count) is not int or count != expected or type(replay_pairs) is not list or len(replay_pairs) != total
            or any(type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not int
                   for pair in replay_pairs)):
        raise ValueError(f"Expected {total} diagnostic replays in the proposal receipt")
    pairs = {tuple(pair) for pair in replay_pairs}
    screen = set(fixed_pairs(study))
    counts = Counter(instance for instance, _ in pairs)
    expected_counts = {instance: expected for instance, _ in screen}
    if len(pairs) != total or not pairs <= screen or counts != expected_counts:
        raise ValueError(f"Expected {expected} frozen diagnostic replay(s) per benchmark")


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
            if row.get("benchmarks") != list(study.benchmarks):
                raise ValueError("The proposal used evidence outside the configured benchmarks")
            if "replays_per_benchmark" in study.config:
                _check_replay_receipt(study, row)
            if layers is not None or "outer_layers" in row:
                if layers is None or validate_outer_layers(row.get("outer_layers")) != layers:
                    raise ValueError("The proposal used a different pinned outer layer set")
            receipts.append(row)
        else:
            pending.append(task(f"propose-{state['wave']}-{index}", "propose", file,
                                state["wave"], index, seed, state["parent"]))
    return receipts, pending


def validate_proposal_task(study, state, wave, index, seed, parent):
    if state["done"] or (wave, parent) != (state["wave"], state["parent"]):
        raise ValueError("The proposal has a stale parent or wave")
    seeds = selection.proposal_seeds(state, count=study.config["outer"]["proposal_wave"])
    if type(index) is not int or not 1 <= index <= len(seeds) or type(seed) is not int or seed != seeds[index - 1]:
        raise ValueError("The proposal index and seed must match the active wave")


def lineage(study, inputs):
    path = study.run / LINEAGE
    fixed = [list(key) for key in sorted(fixed_pairs(study))]
    layers = inputs["outer_layers"]
    seed_root = inputs["seed_root"]
    target_gen = inputs["target_generation"]
    max_waves = inputs["max_waves"]
    max_attempts = inputs["max_attempts_per_generation"]
    if path.is_file():
        record = read_json(path)
        state = record["state"]
        if (record["binding"] != study.binding or record["inputs"] != inputs
                or state["seed"] != seed_root
                or state["outer_layers"] != layers or state["target_promotions"] != target_gen
                or state.get("max_waves") != max_waves
                or state.get("max_attempts_per_generation") != max_attempts
                or state["quick"] is not True or len(record["elections"]) != state["wave"]
                or state["fixed_pairs"] != fixed):
            raise ValueError("The lineage uses different frozen experiment inputs")
        return record
    state = selection.new_state("base", seed=seed_root, fixed_pairs=fixed,
                                target_promotions=target_gen, quick=True,
                                max_waves=max_waves, max_attempts_per_generation=max_attempts)
    state.update(benchmarks=list(study.benchmarks), outer_layers=layers)
    record = {"binding": study.binding, "inputs": inputs, "state": state, "elections": []}
    atomic_json(path, record)
    return record


def quick_proposal_admission(study, state, receipts, options):
    required = options["required_children"]
    path = study.run / "output/waves" / str(state["wave"]) / "admission.json"
    children = selection.select_children(state, receipts, **options)
    if path.is_file():
        admission = read_json(path)
        by_index = {row["proposal_index"]: row for row in receipts}
        selected = admission["proposals"]
        if (admission["parent"] != state["parent"] or len(selected) != required
                or any(by_index.get(row["proposal_index"]) != row for row in selected)
                or selection.select_children(state, selected, **options) != selected):
            raise ValueError("The frozen quick-cycle proposals changed")
        return selected
    if len(children) == required:
        workflow.snapshot_files(path, {"parent": state["parent"], "proposals": children})
    return children


def candidate_selection(study, current, inputs, *, max_proposals=1):
    state = current["state"]
    pairs = fixed_pairs(study)
    receipts, pending = proposal_tasks(study, state)
    required = inputs["required_children"]
    options = {"wave_size": study.config["outer"]["proposal_wave"], "required_children": required}
    selected = quick_proposal_admission(study, state, receipts, options)
    sufficient = len(selected) == required
    if not sufficient and pending:
        return "propose", pending[:max_proposals]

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
             "replays_per_benchmark": study.config["replays_per_benchmark"],
             "outer_layers": list(study.config["outer_layers"])}
    atomic_json(study.run / LINEAGE, {**current, "state": updated, "elections": [*current["elections"], entry]})
    return "advance", []


def replay_policy(state):
    return "bottom_half" if state["attempt"] > 3 else "lowest"


def publish_index(study, record, inputs):
    """Publish descriptive in-loop selection summaries (without post-selection bootstrap CIs)."""
    state = record["state"]
    target_gen = inputs["target_generation"]
    status = state.get("status", "completed")
    promotions = [row for row in record["elections"] if row["reason"] == "promoted"]
    accepted = ["base", *(row["winner"] for row in promotions)]
    completed_gen = len(accepted) - 1
    if completed_gen != state["generation"] or accepted[-1] != state["parent"]:
        raise ValueError("The accepted lineage does not match the recorded promotions")
    if status == "completed" and completed_gen != target_gen:
        raise ValueError(f"The accepted E{target_gen} does not match the recorded promotions")
    pairs = fixed_pairs(study)
    generations = {}
    for index, label in enumerate(accepted):
        rows = scores(study, label, pairs)
        by_benchmark = {benchmark: _score_summary([row for row in rows if row["instance"].endswith(f"/{benchmark}")])
                        for benchmark in study.benchmarks}
        summary = _score_summary(rows)
        entry = {"editor": label, **summary, "by_benchmark": by_benchmark}
        if index > 0:
            # Point difference on the selection pairs only; confidence intervals require independent pairs (`r3 confirm`).
            entry["selection_mean_gain_vs_E0"] = summary["mean_R"] - generations["E0"]["mean_R"]
        generations[f"E{index}"] = entry
    workflow.snapshot_files(study.run / INDEX, {
        "binding": study.binding,
        "status": status,
        "selection_only": True,
        "confidence_intervals_note": "Selection pairs suffer post-selection optimism; run `r3 confirm` on independent fresh seeds for 95% CIs.",
        "target_generation": target_gen,
        "completed_generations": completed_gen,
        "waves_used": state["wave"],
        "fixed_pairs": state["fixed_pairs"],
        "lineage": LINEAGE.as_posix(),
        "generations": generations,
    })
    metrics = {f"{label}_mean_R": row["mean_R"] for label, row in generations.items()}
    workflow.snapshot_files(study.run / workflow.METRICS, {
        "status": status,
        "generations": completed_gen,
        "target_generation": target_gen,
        "waves_used": state["wave"],
        **metrics,
    })


def workflow_tasks(study, *, max_proposals=1):
    if max_proposals < 1:
        raise ValueError("max_proposals must be positive")
    scoped = scoped_study(study)
    inputs = cycle_inputs(study.run, scoped)
    phase = import_baseline(scoped, inputs["baseline"])
    if phase != "ready":
        return phase, []
    record = lineage(scoped, inputs)
    if record["state"]["done"]:
        publish_index(scoped, record, inputs)
        status = record["state"].get("status", "completed")
        return ("done" if status == "completed" else status), []
    return candidate_selection(scoped, record, inputs, max_proposals=max_proposals)


def perform(study, item):
    scoped = scoped_study(study)
    inputs = cycle_inputs(study.run, scoped)
    state = lineage(scoped, inputs)["state"]
    if item.stage == "propose":
        from r3.self_edit.propose import generate

        wave, index, seed, parent = item.args
        validate_proposal_task(scoped, state, wave, index, seed, parent)
        evidence = scores(scoped, parent, fixed_pairs(scoped))
        generate(scoped, evidence, parent, (study.run / proposal_file(wave, index)).parent, seed=seed, index=index,
                 replay_policy=replay_policy(state), quick=True)
    elif item.stage == "session":
        from r3.self_edit.models import Models

        models = Models(Path(scoped.editor()["model_path"]), study.run / "output/models", allow_float32=True)
        label, target, benchmark, seed = item.args
        workflow.score_session(scoped, label, target, benchmark, seed, models.adapter(label))
    else:
        raise ValueError(f"Unknown R^3 stage: {item.stage}")

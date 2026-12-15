"""Calibration probe, independent confirmation, and direct solver evaluation for R^3."""

from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
import re
from statistics import fmean
import time

from r3.evaluation import runner as workflow
from r3.evaluation.cases import load_cases
from r3.evaluation.scoring import DEFAULT_NORM_LIMIT, paired_gain, score_repair
from r3.evaluation.tasks import task
from r3.self_edit import runner as cycle
from r3.self_edit.paired_selection import SEED_SPACE, fresh_editor_seeds
from r3.storage import atomic_json, lock, read_json


CONFIRM_INPUTS = "confirm_inputs.json"
CONFIRM_SUMMARY = "confirm_summary.json"


def _sample_cases(cases, limit, *, exclude_ids=()):
    excluded = set(exclude_ids)
    ordered = [row for row in sorted(cases, key=workflow.rank_id) if row["id"] not in excluded]
    return ordered[:limit] if limit and len(ordered) > limit else ordered


def _override_generation(base_config, *, max_tokens, thinking_tokens):
    def gen(case):
        return {**base_config["target_sampling"], "max_tokens": max_tokens, "thinking_tokens": thinking_tokens}
    return gen


def run_probe(study, *, limit=128, max_tokens=None, thinking_tokens=None, output=None):
    """Calibrate target accuracy & throughput on a deterministic sample before full baseline."""
    from r3.self_edit.diagnostic import target_runtime

    target_name = study.scoring_targets()[0]
    target_cfg = study.target(target_name)
    out_dir = Path(output) if output is not None else (study.run / "output/probe")
    out_dir.mkdir(parents=True, exist_ok=True)

    override = None
    if max_tokens is not None or thinking_tokens is not None:
        tok = 512 if max_tokens is None else max_tokens
        think = 0 if thinking_tokens is None else thinking_tokens
        override = _override_generation(study.config, max_tokens=tok, thinking_tokens=think)

    summary = {"target": target_name, "binding": study.binding, "limit": limit, "benchmarks": {}}
    with target_runtime(target_cfg, out_dir / "target-service") as runtime:
        for benchmark in (*study.benchmarks, "anchors"):
            sample = _sample_cases(study.cases[benchmark], limit)
            started = time.monotonic()
            rows = runtime.evaluate(sample, generation_override=override)
            elapsed = time.monotonic() - started
            passed = sum(row["passed"] for row in rows)
            acc = passed / len(rows) if rows else 0.0
            length_cuts = sum(row["finish_reason"] == "length" for row in rows)
            avg_chars = fmean(len(row["output"]) for row in rows) if rows else 0.0
            gen_cfg = override(sample[0]) if override else target_cfg["generation"][benchmark]
            summary["benchmarks"][benchmark] = {
                "n": len(rows),
                "passed": passed,
                "accuracy": acc,
                "length_truncated": length_cuts,
                "avg_output_chars": avg_chars,
                "max_tokens": gen_cfg["max_tokens"],
                "thinking_tokens": gen_cfg["thinking_tokens"],
                "elapsed_seconds": elapsed,
                "cases_per_second": len(rows) / elapsed if elapsed > 0 else 0.0,
            }
            atomic_json(out_dir / f"rows-{benchmark}.json", rows)
    atomic_json(out_dir / "probe_summary.json", summary)
    return summary


def _accepted_generations(evolve_run):
    lineage = read_json(evolve_run / cycle.LINEAGE)
    accepted = ["base", *(row["winner"] for row in lineage["elections"] if row["reason"] == "promoted")]
    return {f"E{idx}": label for idx, label in enumerate(accepted)}


def _study_splits(evolve_run, *, study=None, frozen=None):
    if study is None:
        study = workflow.study_from_run(evolve_run)
    if frozen is None:
        frozen = read_json(evolve_run / workflow.FROZEN)
    if frozen["binding"] != study.binding:
        raise ValueError("Frozen splits disagree with evolve run binding")
    return study, frozen


def _all_evolution_seeds(evolve_run, study):
    lineage = evolve_run / cycle.LINEAGE
    return cycle.evolution_seeds(study, read_json(lineage) if lineage.is_file() else {})


def _confirmation_seeds(study, count, seeds, *, stream="confirm", evolve_run=None):
    selection = _all_evolution_seeds(study.run if evolve_run is None else evolve_run, study)
    if seeds is None:
        return fresh_editor_seeds(int(study.config.get("seed_root", 20261209)), selection,
                                  count=count, stream=stream)
    fresh = list(seeds)
    if not fresh or any(type(seed) is not int or not 0 <= seed < SEED_SPACE for seed in fresh):
        raise ValueError("Confirmation seeds must be integers in 0 <= seed < 2**31")
    if len(set(fresh)) != len(fresh) or {seed % SEED_SPACE for seed in selection}.intersection(fresh):
        raise ValueError("Confirmation seeds must be unique and strictly disjoint from selection seeds")
    return fresh


def _same_seed_request(study, evolve_run, pinned, count, seeds, *, stream="confirm"):
    if seeds is None:
        return len(pinned) == count
    return pinned == _confirmation_seeds(study, count, seeds, stream=stream, evolve_run=evolve_run)


def _bound_editor_from_dir(models_dir, editor_id):
    """Resolve an already-published adapter path and identity without importing torch/safetensors."""
    if editor_id == "base":
        return editor_id, None, None
    if not isinstance(editor_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", editor_id):
        raise ValueError("invalid model identifier")
    adapter = Path(models_dir) / editor_id / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"missing model adapter: {editor_id}")
    return editor_id, adapter, workflow.adapter_identity(adapter)


def _fresh_receipt(output, label, target, benchmark, seed):
    return output / "receipts" / label / target / benchmark / f"{seed}.json"


def _confirm_binding(evolve_run, study, target, benchmark, seed, bound_editor):
    editor_id, _, adapter_id = bound_editor
    return {
        "study": study.binding,
        "evolve_run": str(evolve_run),
        "instance": f"{target}/{benchmark}",
        "seed": seed,
        "editor": editor_id,
        "editor_adapter_identity": adapter_id,
    }


def _read_fresh_receipt(path, binding, label, study, target):
    row = read_json(path)
    if row.get("confirm_binding") != binding:
        raise ValueError(f"Confirmation receipt binding mismatch for {label}/{binding['instance']}/{binding['seed']}")
    workflow.validate_session_score(study, target, row)
    return row


def _fresh_session_tasks(evolve_run, output, study, seeds, editors):
    sessions = {label: [] for label in editors}
    pending = []
    for target, benchmark in study.instance_keys():
        for label, bound_editor in editors.items():
            for seed in seeds:
                path = _fresh_receipt(output, label, target, benchmark, seed)
                if path.is_file():
                    binding = _confirm_binding(evolve_run, study, target, benchmark, seed, bound_editor)
                    sessions[label].append(_read_fresh_receipt(path, binding, label, study, target))
                else:
                    pending.append(task(f"confirm-session-{label}-{target}-{benchmark}-{seed}",
                                        "confirm-session", path, label, target, benchmark, seed))
    return sessions, pending


def _run_fresh_session(evolve_run, output, label, target, benchmark, seed, *, study, frozen,
                       bound_editor, services=None, target_cfg=None):
    from r3.self_edit.diagnostic import run_session, shared_runtime

    if (target, benchmark) not in study.instance_keys():
        raise ValueError(f"Inactive confirmation instance: {target}/{benchmark}")
    binding = _confirm_binding(evolve_run, study, target, benchmark, seed, bound_editor)
    receipt = _fresh_receipt(output, label, target, benchmark, seed)
    session_dir = output / "trajectories" / label / target / benchmark / str(seed)
    with lock(session_dir / "session.lock"):
        if receipt.is_file():
            return _read_fresh_receipt(receipt, binding, label, study, target)
        split = frozen["instances"][binding["instance"]]
        diagnostic = [{"case": row, **row["base"]} for row in split["diag"]]
        if target_cfg is None:
            target_cfg = study.target(target)
        active = nullcontext(services) if services is not None else shared_runtime(
            study.editor(), target_cfg, session_dir, capture=True,
        )
        with active as (editor, runtime):
            session = run_session(runtime, editor, diagnostic, session_dir / "diagnostic",
                                  editor_seed=seed, editor_adapter=bound_editor[1],
                                  seconds=study.config["inner"]["seconds"])
            runtime.release_capture_model()
            if session.adapter is None:
                fail, nom, rank = [], [], None
            else:
                fail = [row["passed"] for row in runtime.evaluate(split["fail"], adapter=session.adapter)]
                nom = [row["passed"] for row in runtime.evaluate(split["nom"], adapter=session.adapter)]
                rank = max(right.shape[0] for _, right in session.factors.values())
        score = score_repair(fail, nom, session.rel_norms, session.trials, submitted_patch=session.adapter is not None,
                             rank=rank, rank_cap=target_cfg["rank"],
                             norm_limit=target_cfg.get("frobenius_fraction", DEFAULT_NORM_LIMIT))
        row = {
            **score,
            "confirm_binding": binding,
            "instance": binding["instance"],
            "seed": seed,
            "editor": binding["editor"],
            "editor_adapter_identity": binding["editor_adapter_identity"],
            "stop": session.stop,
            "turns": session.transcript["turns"],
        }
        atomic_json(receipt, row)
        return row


def _load_confirmation_inputs(path, evolve_run, study, accepted):
    inputs = read_json(path)
    if (inputs["study"] != study.binding or inputs["evolve_run"] != str(evolve_run)
            or not inputs["generations"]
            or any(label not in accepted or accepted[label] != editor for label, editor in inputs["generations"].items())):
        raise ValueError("Confirmation receipt binding mismatch in frozen confirmation inputs")
    _confirmation_seeds(study, None, inputs["confirmation_seeds"], evolve_run=evolve_run)
    return inputs


def _confirmation_inputs(evolve_run, output, seeds_per_benchmark, generations, seeds):
    study, frozen = _study_splits(evolve_run)
    path = output / CONFIRM_INPUTS
    with lock(path.with_suffix(".lock")):
        accepted = _accepted_generations(evolve_run)
        if path.is_file():
            inputs = _load_confirmation_inputs(path, evolve_run, study, accepted)
            if (generations and list(dict.fromkeys(generations)) != list(inputs["generations"])
                    or not _same_seed_request(study, evolve_run, inputs["confirmation_seeds"], seeds_per_benchmark, seeds)):
                raise ValueError(f"frozen receipt changed: {CONFIRM_INPUTS}")
        else:
            fresh = _confirmation_seeds(study, seeds_per_benchmark, seeds, evolve_run=evolve_run)
            selected = dict.fromkeys(generations or ("E0", next(reversed(accepted))))
            inputs = {"study": study.binding, "evolve_run": str(evolve_run),
                      "generations": {label: accepted[label] for label in selected},
                      "confirmation_seeds": fresh, "selection_seeds": _all_evolution_seeds(evolve_run, study)}
            atomic_json(path, inputs)
    models_dir = evolve_run / "output/models"
    editors = {label: _bound_editor_from_dir(models_dir, editor)
               for label, editor in inputs["generations"].items()}
    return study, frozen, inputs, editors


def _finish_confirmation(output, study, inputs, sessions):
    seed_root = int(study.config.get("seed_root", 20261209))
    report = {
        "kind": "independent_fresh_seed_confirmation",
        **{key: inputs[key] for key in ("evolve_run", "selection_seeds", "confirmation_seeds", "generations")},
        "sessions": sessions,
        "by_benchmark": {},
    }

    if "E0" in report["sessions"]:
        e0_rows = report["sessions"]["E0"]
        e0_r = [row["R"] for row in e0_rows]
        report["paired_vs_E0"] = {
            g: paired_gain([row["R"] for row in rows], e0_r, seed=seed_root)
            for g, rows in report["sessions"].items() if g != "E0"
        }
        for benchmark in study.benchmarks:
            e0_b = [row["R"] for row in e0_rows if row["instance"].endswith(f"/{benchmark}")]
            report["by_benchmark"][benchmark] = {
                g: paired_gain(
                    [row["R"] for row in rows if row["instance"].endswith(f"/{benchmark}")],
                    e0_b, seed=seed_root,
                )
                for g, rows in report["sessions"].items() if g != "E0"
            }
    atomic_json(output / CONFIRM_SUMMARY, report)
    return report


def confirm_evolution(evolve_run, output, *, seeds_per_benchmark=8, generations=None, seeds=None):
    """Confirm evolved editors on strictly disjoint fresh seeds with 95% bootstrap intervals."""
    from r3.self_edit.diagnostic import shared_runtime

    evolve_run = Path(evolve_run).resolve(strict=True)
    output = Path(output).resolve()
    with lock(output / "experiment.lock"):
        study, frozen, inputs, editors = _confirmation_inputs(evolve_run, output, seeds_per_benchmark, generations, seeds)
        fresh = inputs["confirmation_seeds"]
        sessions, pending = _fresh_session_tasks(evolve_run, output, study, fresh, editors)
        for (target, benchmark), tasks in groupby(pending, key=lambda item: item.args[1:3]):
            target_cfg = study.target(target)
            with shared_runtime(study.editor(), target_cfg, output / f"service-{target}-{benchmark}",
                                capture=True) as services:
                for item in tasks:
                    label = item.args[0]
                    _run_fresh_session(evolve_run, output, *item.args, study=study, frozen=frozen,
                                       bound_editor=editors[label], services=services, target_cfg=target_cfg)
        if pending:
            sessions, _ = _fresh_session_tasks(evolve_run, output, study, fresh, editors)
        report = _finish_confirmation(output, study, inputs, sessions)
        atomic_json(output / "confirmation.json", report)
        return report


def transfer_solver(evolve_run, output, *, thinking_tokens=2048, max_tokens=4096,
                    generations=None, benchmarks=None, limit=200):
    """Evaluate evolved 27B editors (E0..Ek) directly as solvers in Thinking and No-Think modes."""
    from r3.self_edit.diagnostic import target_runtime
    from r3.self_edit.models import Models

    evolve_run = Path(evolve_run).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    study = workflow.study_from_run(evolve_run)
    frozen = read_json(evolve_run / workflow.FROZEN)
    target_name = study.scoring_targets()[0]
    target_cfg = study.target(target_name)
    # Bump serving max_lora_rank to support cumulative E1-E4 adapters (up to rank 256).
    target_cfg = {**target_cfg, "rank": max(int(target_cfg["rank"]), int(study.editor()["serving_max_rank"]))}

    all_gens = _accepted_generations(evolve_run)
    selected_gens = list(generations) if generations else ["E0", f"E{len(all_gens) - 1}"]
    selected_benchmarks = list(benchmarks) if benchmarks else list(study.benchmarks)
    populations = study.cases
    extra = tuple(dict.fromkeys(name for name in selected_benchmarks if name not in populations))
    if extra:
        populations = {**populations, **load_cases(evolve_run.parent / study.config["source_cases"], required=extra)}
    models = Models(Path(study.editor()["model_path"]), evolve_run / "output/models", allow_float32=True)

    # Exclude cases shown to the editor during inner diagnostic sessions.
    diagnostic = [row for split in frozen["instances"].values() for row in split.get("diag", ())]
    diag_ids = {row["id"] for row in diagnostic}

    modes = {
        "thinking": _override_generation(study.config, max_tokens=max_tokens, thinking_tokens=thinking_tokens),
        "nothink": _override_generation(study.config, max_tokens=512, thinking_tokens=0),
    }

    report = {
        "kind": "solver_transfer",
        "evolve_run": str(evolve_run),
        "thinking_tokens": thinking_tokens,
        "max_tokens": max_tokens,
        "excluded_diag_cases": len(diag_ids),
        "generations": {g: all_gens[g] for g in selected_gens},
        "benchmarks": selected_benchmarks,
        "results": {},
        "paired_vs_E0": {},
    }

    with target_runtime(target_cfg, output / "service", verify_thinking_off=True) as runtime:
        for mode_name, gen_fn in modes.items():
            report["results"][mode_name] = {}
            report["paired_vs_E0"][mode_name] = {}
            for benchmark in selected_benchmarks:
                cases = _sample_cases(populations[benchmark], limit, exclude_ids=diag_ids)
                per_gen_scores = {}
                for gen_label in selected_gens:
                    adapter_id = all_gens[gen_label]
                    adapter = models.adapter(adapter_id)
                    rows = runtime.evaluate(cases, adapter=adapter, generation_override=gen_fn)
                    atomic_json(output / f"solver-{mode_name}-{benchmark}-{gen_label}.json", rows)
                    outcomes = [int(row["passed"]) for row in rows]
                    per_gen_scores[gen_label] = outcomes
                    report["results"][mode_name].setdefault(benchmark, {})[gen_label] = {
                        "n": len(rows),
                        "passed": sum(outcomes),
                        "accuracy": fmean(outcomes) if outcomes else 0.0,
                        "length_truncated": sum(row["finish_reason"] == "length" for row in rows),
                    }
                if "E0" in per_gen_scores:
                    for gen_label in selected_gens:
                        if gen_label != "E0":
                            report["paired_vs_E0"][mode_name].setdefault(benchmark, {})[gen_label] = paired_gain(
                                per_gen_scores[gen_label], per_gen_scores["E0"],
                                seed=int(study.config.get("seed_root", 20261209)),
                            )
    atomic_json(output / "solver_transfer.json", report)
    return report

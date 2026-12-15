"""Transfer development-selected 2B patches to the held-out MBPP test set after selection."""

from collections import Counter
from contextlib import ExitStack
from functools import cache, partial
from pathlib import Path
from statistics import fmean

from r3_coding.evaluation import runner as workflow
from r3_coding.evaluation.cases import load_holdout
from r3_coding.self_edit import runner as cycle
from r3_coding.storage import atomic_json, read_json


SUMMARY = Path("results/heldout-summary.json")


def overlap(development, test):
    def stem(case):
        return case["prompt"].split("\n\nYour Python function must satisfy these examples:")[0].strip()

    statements = {stem(row) for row in development}
    return {row["id"] for row in test if stem(row) in statements}


def counts(rows, original, omit=()):
    pairs = Counter((base["passed"], row["passed"]) for base, row in zip(original, rows, strict=True)
                    if row["id"] not in omit)
    return {"count": pairs.total(), "passed": pairs[True, True] + pairs[False, True],
            "base_passed": pairs[True, True] + pairs[True, False],
            "recovered": pairs[False, True], "lost": pairs[True, False]}


def summarize(items):
    size = items[0]["count"]
    if len({row["seed"] for row in items}) != len(items) or not size:
        raise ValueError("Expected distinct seeds and a non-empty test panel")
    return {"seeds": len(items), "questions": size, "submitted": sum(row["submitted"] for row in items),
            "sum_passed": sum(row["passed"] for row in items),
            "mean_passed": fmean(row["passed"] for row in items),
            "accuracy": sum(row["passed"] for row in items) / (size * len(items)),
            "mean_recovered": fmean(row["recovered"] for row in items),
            "mean_lost": fmean(row["lost"] for row in items)}


def _patch(study, baseline, score):
    label, seed = score["editor"], score["seed"]
    trace = Path("output/trajectories") / label / "qwen35-2b/mbpp" / str(seed) / "diagnostic/record.json"
    origin = baseline if label == "base" else study.run
    if Path(score["trajectory"]) != trace or read_json(origin / trace)["submitted"] != score["submitted_patch"]:
        raise ValueError("The terminal patch does not match its development session")
    if not score["submitted_patch"]:
        return None
    patch = origin / trace.with_name("submitted.safetensors")
    if workflow.digest(patch) != score["patch_sha256"]:
        raise ValueError("The submitted 2B factors changed after development scoring")
    return patch


def _adapter(target, directory, patch):
    from r3_coding.self_edit.models import Models
    from r3_coding.self_edit.submission import load_submission

    registry = Models(Path(target["model_path"]), directory, allow_float32=True)
    candidate, reason = registry.candidate("base", load_submission(patch), "heldout")
    if reason:
        raise ValueError(f"Invalid terminal adapter: {reason}")
    return registry.adapter(candidate)


def _rows(path, cases, binding, runtime, *, original=None, adapter=None):
    if path.is_file():
        saved = read_json(path)
        if saved["binding"] != binding:
            raise ValueError(f"Test inputs or submitted patch changed for {path}")
        rows = saved["rows"]
    elif original is not None and adapter is None:
        rows = original
    else:
        rows = runtime().evaluate(cases, adapter=adapter() if adapter else None)
    if ([row["id"] for row in rows] != [case["id"] for case in cases]
            or any(type(row["passed"]) is not bool for row in rows)):
        raise ValueError(f"Test outcomes do not match the requested panel for {path}")
    if not path.is_file():
        atomic_json(path, {"binding": binding, "rows": rows})
    return rows


def terminal_evaluation(study):
    inputs = cycle.cycle_inputs(study.run)
    record = cycle.lineage(study, inputs)
    frozen = cycle.frozen_selection(study, record)
    if read_json(study.run / cycle.SELECTION) != frozen:
        raise ValueError("The development lineage changed after selection")
    baseline = cycle.baseline_path(study.run, inputs["baseline"])
    labels = {"E0": "base", f"E{frozen['generation']}": frozen["parent"]}
    path = study.run.parent / study.config["holdout_cases"]
    panels = load_holdout(path)
    omit = overlap(study.cases["mbpp"], panels["mbpp"])
    target = study.target("qwen35-2b")
    output = study.run / "output"
    held = output / "heldout"
    binding = {"lineage_sha256": frozen["lineage_sha256"], "cases_sha256": workflow.digest(path),
               "target_config": target}
    original, attempts = {}, []
    tables = {"mbpp": {}, "mbpp_dedup": {}}

    # Delay loading the model and materializing adapters until a missing receipt needs inference.
    with ExitStack() as stack:
        @cache
        def runtime():
            from r3_coding.self_edit.diagnostic import target_runtime

            return stack.enter_context(target_runtime(target, output / "terminal-target"))

        for name, cases in panels.items():
            original[name] = _rows(held / "original-2b" / f"{name}.json", cases, binding, runtime)
        for panel, table in tables.items():
            base = original["mbpp"]
            stats = counts(base, base, omit if panel == "mbpp_dedup" else ())
            table["original_2b"] = {"questions": stats["count"], "passed": stats["passed"],
                                    "accuracy": stats["passed"] / stats["count"]}

        for generation, label in labels.items():
            by_panel = {name: [] for name in tables}
            for score in cycle.scores(study, label, cycle.fixed_pairs(study)):
                seed = score["seed"]
                patch = _patch(study, baseline, score)
                stamp = {"editor": label, "seed": seed, "submitted": patch is not None,
                         "patch_sha256": score["patch_sha256"]}
                directory = output / "terminal-adapters" / label / str(seed)
                adapter = cache(partial(_adapter, target, directory, patch)) if patch else None
                for name, cases in panels.items():
                    file = held / label / str(seed) / f"{name}.json"
                    rows = _rows(file, cases, {**binding, **stamp, "benchmark": name}, runtime,
                                 original=original[name], adapter=adapter)
                    if patch is None and rows != original[name]:
                        raise ValueError("An unsubmitted session must reuse the original target answers")
                    item = {**stamp, "benchmark": name, **counts(rows, original[name])}
                    by_panel[name].append(item)
                    attempts.append(item)
                    if name == "mbpp":
                        by_panel["mbpp_dedup"].append({**stamp, **counts(rows, original[name], omit)})
            for name, items in by_panel.items():
                tables[name][generation] = summarize(items)

    if len(labels) > 1:
        final = f"E{frozen['generation']}"
        for table in tables.values():
            table[f"{final}_minus_E0_pp"] = 100 * (table[final]["accuracy"] - table["E0"]["accuracy"])
    summary = {"complete": True, "selection": frozen, "attempts": attempts,
               "excluded_mbpp_ids": sorted(omit), "panels": tables}
    workflow.snapshot_files(study.run / SUMMARY, summary)
    return summary

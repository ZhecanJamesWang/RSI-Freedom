"""Compare fixed-width target scoring with and without an exact zero LoRA."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from r3.evaluation import runner as workflow
from r3.inference.adapters import write_adapter
from r3.inference.static_batch import target_settings
from r3.storage import atomic_json


def _rates(counts, threshold):
    flips = counts["wrong_to_right"] + counts["right_to_wrong"]
    rate = flips / counts["n"]
    return {**counts, "flip_count": flips, "flip_rate": rate, "passed": rate < threshold}


def _compare(sample, base, zero):
    counts = dict.fromkeys(("n", "stable_pass", "stable_fail", "wrong_to_right", "right_to_wrong",
                            "output_changed", "reasoning_changed", "finish_changed"), 0)
    transitions = {(True, True): "stable_pass", (False, False): "stable_fail",
                   (False, True): "wrong_to_right", (True, False): "right_to_wrong"}
    for case, before, after in zip(sample, base, zero, strict=True):
        if before["id"] != case["id"] or after["id"] != case["id"]:
            raise ValueError("Determinism results do not match the sampled case order")
        counts["n"] += 1
        counts[transitions[before["passed"], after["passed"]]] += 1
        for metric, field in (("output_changed", "output"), ("reasoning_changed", "reasoning"),
                              ("finish_changed", "finish_reason")):
            counts[metric] += before[field] != after[field]
    return counts


def check_determinism(study, *, limit=64, max_flip_rate=0.02, output=None):
    from r3.self_edit.diagnostic import target_runtime
    from r3.self_edit.parameters import ParameterStore

    if limit < 1 or not 0 <= max_flip_rate <= 1:
        raise ValueError("Expected a positive limit and a maximum flip rate in [0, 1]")
    samples = {name: sorted(study.cases[name], key=workflow.rank_id)[:limit]
               for name in study.benchmarks}
    if not samples or any(not sample for sample in samples.values()):
        raise ValueError("Every active benchmark must supply at least one case")

    name = study.scoring_targets()[0]
    target = target_settings(study.target(name), 64)
    layer = max(target["editable_layers"])
    weight = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    cache = Path(target["model_path"])
    rows, cols = ParameterStore(cache).metadata[weight]["shape"]
    b = np.zeros((rows, 1), np.float32)
    a = np.ones((1, cols), np.float32)
    delta_frobenius_norm = float(np.linalg.norm(b) * np.linalg.norm(a))
    if delta_frobenius_norm != 0.0:
        raise ValueError("Expected an exact zero LoRA delta")

    output = Path(output) if output is not None else study.run / "output/determinism"
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    with TemporaryDirectory(prefix="zero-lora-", dir=output) as temporary:
        adapter = Path(temporary) / "adapter"
        write_adapter(cache, adapter, [{weight: (b, a)}])
        with target_runtime(target, output / "target-service") as runtime:
            for benchmark, sample in samples.items():
                base = runtime.evaluate(sample, adapter=None)
                zero_lora = runtime.evaluate(sample, adapter=adapter)
                counts[benchmark] = _compare(sample, base, zero_lora)

    combined = {key: sum(row[key] for row in counts.values()) for key in next(iter(counts.values()))}
    overall = _rates(combined, max_flip_rate)
    summary = {
        "target": name, "weight": weight, "limit": limit, "batch_size": 64,
        "max_flip_rate": max_flip_rate, "delta_frobenius_norm": delta_frobenius_norm,
        "benchmarks": {key: _rates(row, max_flip_rate) for key, row in counts.items()},
        "overall": overall, "passed": overall["passed"],
    }
    atomic_json(output / "determinism_summary.json", summary)
    return summary

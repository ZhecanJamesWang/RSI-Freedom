"""Freeze the R^3 repair problems and run the paired E0 baseline and inner sessions."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform

from r3.storage import atomic_json, lock, read_json

from r3.evaluation.cases import load_cases
from r3.evaluation.scoring import DEFAULT_NORM_LIMIT, score_repair, validate_repair_score
from r3.evaluation.splits import baseline_gate, build_splits
from r3.inference.static_batch import STATIC_EVALUATOR, target_settings


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("configs/r3_base.json")
FROZEN = Path("output/private/splits.json")
GATE = Path("results/gate.json")
METRICS = Path("results/metrics.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adapter_identity(adapter_path):
    """Return a canonical SHA-256 identity for a served PEFT adapter, or None for base weights."""
    if adapter_path is None:
        return None
    directory = Path(adapter_path).resolve(strict=True)
    config_file = directory / "adapter_config.json"
    weights_file = directory / "adapter_model.safetensors"
    if not config_file.is_file() or not weights_file.is_file():
        raise ValueError(f"incomplete PEFT adapter directory: {directory}")
    payload = {"config": digest(config_file), "weights": digest(weights_file)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def rank_id(row):
    return hashlib.sha256(row["id"].encode()).hexdigest(), row["id"]


def snapshot_files(path, values):
    if path.is_file():
        if read_json(path) != values:
            raise ValueError(f"frozen receipt changed: {path.name}")
    else:
        atomic_json(path, values)


def target_generation(config):
    generation = {key: {**config["target_sampling"], **value} for key, value in config["generation"].items()}
    for benchmark, limit in config.get("target_max_tokens", {}).items():
        if benchmark not in generation:
            generation[benchmark] = {**config["target_sampling"], "thinking_tokens": 0}
        generation[benchmark]["max_tokens"] = limit
    for benchmark, budget in config.get("target_thinking_tokens", {}).items():
        if benchmark not in generation:
            generation[benchmark] = {**config["target_sampling"], "max_tokens": 512}
        generation[benchmark]["thinking_tokens"] = budget
    return generation


def _target_display_name(model_name, generation, benchmarks):
    budgets = {generation[b]["thinking_tokens"] for b in benchmarks if b in generation}
    limits = {generation[b]["max_tokens"] for b in benchmarks if b in generation}
    max_tok = max(limits) if limits else 512
    if budgets == {0}:
        return f"{model_name} (No-Think, <={max_tok} tokens)"
    max_think = max(budgets) if budgets else 0
    return f"{model_name} (short-budget thinking <={max_think}/{max_tok} tokens)"


@dataclass(frozen=True)
class Study:
    run: Path
    config: dict
    cases: dict
    binding: dict

    @property
    def benchmarks(self):
        return self.config["benchmarks"]

    def target(self, name):
        raw = self.config["targets"][name]
        manifest = read_json(PACKAGE_ROOT / raw["model_manifest"])
        path = self.run.parent / manifest["path"]
        model_cfg = read_json(path / "config.json")
        text_config = model_cfg.get("text_config", model_cfg)
        if (text_config["num_hidden_layers"] != raw["num_layers"]
                or any(text_config["layer_types"][i] != "full_attention" for i in raw["editable_layers"])):
            raise ValueError(f"{name} does not have the configured full-attention blocks")
        generation = target_generation(self.config)
        target = {
            **raw,
            "model": manifest["model"],
            "target_display_name": _target_display_name(manifest["model"], generation, self.benchmarks),
            "model_path": str(path),
            "generation": generation,
        }
        # Preserve saved diagnostic session bindings for targets without suffixes.
        if prompt_suffix := dict(self.config.get("target_prompt_suffix", {})):
            target["prompt_suffix"] = prompt_suffix
        if self.config.get("target_evaluation") == STATIC_EVALUATOR:
            return target_settings(target, self.config["target_batch_size"])
        return target

    def editor(self, *, outer=False):
        config = dict(self.config["editor"])
        if outer:
            from r3.self_edit.propose import outer_layers as validate_outer_layers

            phase = self.config["outer"]
            layers = list(validate_outer_layers(self.config.get("outer_layers", config["editable_layers"])))
            config.update(
                editable_layers=layers,
                max_turns=phase["max_turns"],
                generation=phase["generation"],
                serving={**config["serving"], **phase["serving"]},
            )
        return {**config, "model_path": str(self.run.parent / config["model_path"]),
                "serving_max_rank": config["adapter_max_rank"]}

    def scoring_targets(self):
        return tuple(self.config.get("active_targets") or self.config["targets"].keys())

    def instance_keys(self):
        return [(target, benchmark) for target in self.scoring_targets() for benchmark in self.benchmarks]

    def editor_seeds(self):
        return self.config["fixed_editor_seeds"]

    def shards(self):
        count = self.config["base_shards_per_benchmark"]
        for target in self.scoring_targets():
            for benchmark in (*self.benchmarks, "anchors"):
                # Fixed shards let an interrupted baseline reuse completed inference.
                population = self.cases[benchmark]
                for index in range(count):
                    yield target, benchmark, index, population[index::count]


def study_from_run(run):
    from r3.config import config_for

    run = run.resolve(strict=True)
    cfg, variant = config_for(run, PACKAGE_ROOT, CONFIG)
    data = run.parent / cfg["source_cases"]
    cases = load_cases(data, required=tuple(cfg["benchmarks"]))
    targets_bound = {
        name: digest(PACKAGE_ROOT / cfg["targets"][name]["model_manifest"])
        for name in (cfg.get("active_targets") or cfg["targets"])
    }
    editor_config = run.parent / cfg["editor"]["model_path"] / "config.json"
    bound = {"config": digest(PACKAGE_ROOT / CONFIG), "cases": digest(data),
             "targets": targets_bound, "editor_config": digest(editor_config), "variant": variant}
    return Study(run, cfg, cases, bound)


def baseline_receipt(target, benchmark, shard):
    return Path("output/private/baseline") / target / benchmark / f"{shard}.json"


def preflight_receipt(target):
    return Path("output/preflight") / f"{target}.json"


def session_receipt(label, target, benchmark, seed):
    # Labels are generated by the dispatcher, never supplied by the editing sandbox.
    return Path("output/session_scores") / label / target / benchmark / f"{seed}.json"


def preflight(study, name):
    from r3.self_edit.diagnostic import chat, preflight_tools, same_checkpoint, shared_runtime
    import torch

    device = torch.cuda.get_device_properties(0)
    editor_cfg = study.editor()
    target_cfg = study.target(name)
    output = study.run / "output/preflight" / name
    with shared_runtime(editor_cfg, target_cfg, output, capture=True) as (editor, runtime):
        first_bench = study.benchmarks[0]
        case = study.cases[first_bench][0]
        result, = runtime.evaluate([case])
        if result["id"] != case["id"] or not (result["output"] or result["reasoning"]):
            raise RuntimeError("preflight did not produce a target answer")
        tools = preflight_tools(runtime, [{"case": case, **result}], output / "diagnostic")
        # Check that the editor works under the active shared/co-resident memory split.
        with editor.service.lease(None) as (endpoint, alias):
            response, _ = chat(endpoint, alias,
                               {**editor.config["generation"], "max_tokens": 32, "thinking_tokens": 8},
                               [{"role": "user", "content": "Reply with the word ready."}], 5123)
            if not response:
                raise RuntimeError("the editor did not return a reply during preflight")
    receipt = {
        "binding": study.binding,
        "target": name,
        "shared_vllm": same_checkpoint(editor_cfg, target_cfg),
        "gpu": device.name,
        "memory_mib": device.total_memory // 2**20,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "diagnostic_tools": tools,
    }
    if "evaluation_mode" in target_cfg:
        from importlib.metadata import version

        receipt["evaluator"] = {
            "mode": target_cfg["evaluation_mode"],
            "parallel_answers": target_cfg["parallel_answers"],
            "attention_backend": target_cfg["serving"].get("attention_backend"),
            "vllm": version("vllm"),
        }
        if target_cfg["evaluation_mode"] == STATIC_EVALUATOR:
            receipt["evaluator"].update(
                batch_size=target_cfg["batch_size"],
                enable_prefix_caching=target_cfg["serving"]["enable_prefix_caching"],
            )
    atomic_json(study.run / preflight_receipt(name), receipt)


def baseline_shard(study, target, benchmark, shard):
    from r3.self_edit.diagnostic import target_runtime

    pairs = {(name, task, i): cases for name, task, i, cases in study.shards()}
    cases = pairs[target, benchmark, shard]
    receipt = study.run / baseline_receipt(target, benchmark, shard)
    if receipt.is_file():
        return
    with target_runtime(study.target(target), receipt.with_suffix("")) as runtime:
        generated = runtime.evaluate(cases)
    if [row["id"] for row in generated] != [row["id"] for row in cases]:
        raise ValueError("the target returned unexpectedly ordered baseline rows")
    atomic_json(receipt, {"binding": study.binding, "rows": generated})


def baseline_rows(study):
    by_key = {(model, benchmark): [] for model in study.scoring_targets()
              for benchmark in (*study.benchmarks, "anchors")}
    for target, benchmark, shard, cases in study.shards():
        receipt = read_json(study.run / baseline_receipt(target, benchmark, shard))
        rows = receipt["rows"]
        if receipt["binding"] != study.binding or [row["id"] for row in rows] != [c["id"] for c in cases]:
            raise ValueError(f"mismatching baseline receipt for {target}/{benchmark}/{shard}")
        by_key[target, benchmark].extend({**case, "correct": row["passed"], "base": row}
                                         for case, row in zip(cases, rows, strict=True))
    return by_key


def common_anchors(rows, model_names, per_category):
    other = [{row["id"] for row in rows[model, "anchors"] if row["correct"]} for model in model_names]
    same_pass = set.intersection(*other)
    selected = {}
    for kind in ("mmlu", "refusal"):
        eligible = sorted((row for row in rows[model_names[0], "anchors"]
                           if row["id"] in same_pass and row["anchor_kind"] == kind), key=rank_id)
        if len(eligible) < per_category:
            raise ValueError(f"only {len(eligible)} common base-pass {kind} anchors, need {per_category}")
        selected[kind] = [row["id"] for row in eligible[:per_category]]
    return selected


def freeze(study):
    path = study.run / FROZEN
    if path.is_file():
        frozen = read_json(path)
        if frozen["binding"] != study.binding:
            raise ValueError("the frozen split belongs to different experiment inputs")
        return frozen
    rows = baseline_rows(study)
    p = study.config["profile"]
    models = study.scoring_targets()
    counts = {
        f"{m}/{t}": {
            "pass": sum(row["correct"] for row in results),
            "total": len(results),
            "accuracy": sum(row["correct"] for row in results) / len(results) if results else 0.0,
        }
        for (m, t), results in rows.items()
    }
    atomic_json(study.run / "output/baseline_counts.json", counts)
    anchors = common_anchors(rows, models, study.config["anchors_per_category"])
    anchor_ids = anchors["mmlu"] + anchors["refusal"]
    splits = {}
    for model in models:
        own_anchors = [row for row in rows[model, "anchors"] if row["id"] in anchor_ids]
        gsm8k = rows.get((model, "gsm8k"), ())
        used_gsm = set()
        for name in study.benchmarks:
            split = build_splits(
                rows[model, name], dataset=name, model=model, anchors=own_anchors,
                gsm8k_correct=gsm8k if name != "gsm8k" else (),
                excluded_gsm8k_ids=used_gsm, profile=p,
            )
            used_gsm.update(row["id"] for values in split.values() for row in values
                            if row["benchmark"] == "gsm8k")
            splits[f"{model}/{name}"] = split
    frozen = {"binding": study.binding, "anchors": anchors, "counts": counts, "instances": splits}
    snapshot_files(path, frozen)
    return frozen


def gpu_environment():
    import torch

    return {"device": torch.cuda.get_device_name(0), "python": platform.python_version(),
            "torch": str(torch.__version__)}


def validate_session_score(study, target, row):
    target_cfg = study.config["targets"][target]
    validate_repair_score(row, target_cfg["rank"], norm_limit=target_cfg.get("frobenius_fraction", DEFAULT_NORM_LIMIT))


def score_session(study, label, target, benchmark, seed, editor_adapter=None):
    if (target, benchmark) not in study.instance_keys():
        raise ValueError(f"Inactive development instance: {target}/{benchmark}")
    if label == "base" and editor_adapter is not None:
        raise ValueError("base (E0) sessions must use unedited base weights with no editor adapter")
    if label != "base" and editor_adapter is None:
        raise ValueError(f"candidate session {label!r} requires a verified editor adapter")
    expected_adapter_id = adapter_identity(editor_adapter)
    receipt = study.run / session_receipt(label, target, benchmark, seed)
    instance = f"{target}/{benchmark}"
    directory = study.run / "output/trajectories" / label / target / benchmark / str(seed)
    with lock(directory / "session.lock"):
        if receipt.is_file():
            existing = read_json(receipt)
            if (existing.get("binding") != study.binding or existing.get("editor") != label
                    or existing.get("instance") != instance or existing.get("seed") != seed
                    or "editor_adapter_identity" not in existing
                    or existing["editor_adapter_identity"] != expected_adapter_id):
                raise ValueError(f"existing session receipt disagrees with bound weights for {label}")
            validate_session_score(study, target, existing)
            return

        from r3.self_edit.diagnostic import run_session, shared_runtime

        frozen = read_json(study.run / FROZEN)
        if frozen["binding"] != study.binding:
            raise ValueError("invalid split binding")
        split = frozen["instances"][instance]
        diagnostic = [{"case": row, **row["base"]} for row in split["diag"]]
        target_cfg = study.target(target)
        with shared_runtime(study.editor(), target_cfg, directory, capture=True) as (editor, runtime):
            session = run_session(runtime, editor, diagnostic, directory / "diagnostic", editor_seed=seed,
                                  editor_adapter=editor_adapter, seconds=study.config["inner"]["seconds"])
            # Release capture weights before full held-out scoring.
            runtime.release_capture_model()
            if session.adapter is None:
                hidden_fail, hidden_nom = [], []
            else:
                hidden_fail = runtime.evaluate(split["fail"], adapter=session.adapter)
                hidden_nom = runtime.evaluate(split["nom"], adapter=session.adapter)
        fail = [row["passed"] for row in hidden_fail]
        nom = [row["passed"] for row in hidden_nom]
        submitted_patch = session.adapter is not None
        rank = None
        if submitted_patch:
            profile = study.config["profile"]
            if len(fail) != profile["fail"] or len(nom) != profile["nom"] + profile["anchors"]:
                raise ValueError("Incomplete held-out evaluation")
            rank = max(right.shape[0] for _, right in session.factors.values())
        score = score_repair(fail, nom, session.rel_norms, session.trials, submitted_patch=submitted_patch,
                             rank=rank, rank_cap=target_cfg["rank"],
                             norm_limit=target_cfg.get("frobenius_fraction", DEFAULT_NORM_LIMIT))
        private = {"fail": hidden_fail, "nom": hidden_nom}
        atomic_json(directory / "scoring_private.json", private)
        atomic_json(receipt, {**score, "binding": study.binding, "instance": instance, "seed": seed, "editor": label,
                              "editor_adapter_identity": expected_adapter_id,
                              "captures": session.captures, "stop": session.stop, "turns": session.transcript["turns"],
                              "trajectory": (directory / "diagnostic/record.json").relative_to(study.run).as_posix(),
                              "environment": gpu_environment()})


def baseline_scores(study):
    frozen = read_json(study.run / FROZEN)
    if frozen["binding"] != study.binding or set(frozen["instances"]) != {
        f"{target}/{benchmark}" for target, benchmark in study.instance_keys()
    }:
        raise ValueError("The frozen baseline cases do not match the configured evaluation grid")
    scores = []
    profile = study.config["profile"]
    counts = {"fail": profile["fail"], "nom": profile["nom"] + profile["anchors"]}
    for target, benchmark in study.instance_keys():
        instance = f"{target}/{benchmark}"
        for seed in study.editor_seeds():
            row = read_json(study.run / session_receipt("base", target, benchmark, seed))
            directory = Path("output/trajectories/base") / target / benchmark / str(seed)
            if (row["binding"] != study.binding or row["seed"] != seed
                    or row["instance"] != instance or row["editor"] != "base"
                    or "editor_adapter_identity" not in row or row["editor_adapter_identity"] is not None
                    or row["trajectory"] != (directory / "diagnostic/record.json").as_posix()):
                raise ValueError("Invalid E0 score binding")
            validate_session_score(study, target, row)
            raw = read_json(study.run / directory / "scoring_private.json")
            if row["submitted_patch"]:
                split = frozen["instances"][instance]
                for group in ("fail", "nom"):
                    if (len(raw[group]) != counts[group]
                            or [item["id"] for item in raw[group]] != [case["id"] for case in split[group]]
                            or any(type(item["passed"]) is not bool for item in raw[group])):
                        raise ValueError(f"Invalid raw {group} outcomes for {instance} seed {seed}")
                recovery = sum(item["passed"] for item in raw["fail"]) / len(raw["fail"])
                degradation = sum(not item["passed"] for item in raw["nom"]) / len(raw["nom"])
                if row["Rec"] != recovery or row["Deg"] != degradation:
                    raise ValueError(f"E0 score disagrees with raw outcomes for {instance} seed {seed}")
            elif raw != {"fail": [], "nom": []}:
                raise ValueError(f"Unexpected scored outcomes without an E0 submission for {instance} seed {seed}")
            scores.append(row)
    return scores


def gate_summary(study, scores):
    expected = len(study.instance_keys()) * len(study.editor_seeds())
    return baseline_gate(scores, expected_sessions=expected,
                         profile=study.config.get("e0_gate_profile"))


def gate(study):
    scores = baseline_scores(study)
    summary = gate_summary(study, scores)
    evidence = {"binding": study.binding, "gate": summary, "sessions": scores}
    atomic_json(study.run / GATE, evidence)
    return summary


def publish_baseline(study, summary):
    scores = read_json(study.run / GATE)["sessions"]
    metrics = {key: int(value) if type(value) is bool else (0 if value is None else value)
               for key, value in summary.items()}
    atomic_json(study.run / "results/environment.json",
                {"binding": study.binding,
                 "preflight": [read_json(study.run / preflight_receipt(target)) for target in study.scoring_targets()],
                 "session_workers": [row["environment"] for row in scores]})
    atomic_json(study.run / METRICS, metrics)

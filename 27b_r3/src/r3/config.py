"""Load and freeze named R^3 experiment variants."""

import hashlib
import json
from pathlib import Path

from r3.storage import read_json


CHOICE = Path("study_variant.json")
VARIANTS = Path("configs/r3_variants.json")
DEFAULT_VARIANT = "qwen38_27b_nothink_concise_math_hard_bbh"


def available_variants(package=None):
    if package is None:
        package = Path(__file__).resolve().parent
    return tuple(read_json(package / VARIANTS).keys())


def _definition(package, name):
    catalog = read_json(package / VARIANTS)
    if name not in catalog:
        raise ValueError(f"Unknown R^3 study variant: {name!r}; expected one of {sorted(catalog)}")
    settings = catalog[name]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return settings, {"name": name, "settings_sha256": digest}


def prepare(run, variant=None):
    from r3.evaluation.runner import PACKAGE_ROOT, snapshot_files

    choice = run / CHOICE
    if choice.is_file():
        stored = read_json(choice)
        if variant is not None and stored.get("name") != variant:
            raise ValueError(f"Run directory is frozen to variant {stored.get('name')!r}, not {variant!r}")
        name = stored["name"]
    else:
        name = DEFAULT_VARIANT if variant is None else variant
    _, identity = _definition(PACKAGE_ROOT, name)
    snapshot_files(choice, identity)
    return identity


def config_for(run, package, original):
    config = read_json(package / original)
    stored = read_json(run / CHOICE)
    settings, identity = _definition(package, stored["name"])
    if stored != identity:
        raise ValueError("The frozen R^3 study variant settings changed")

    if "source_cases" in settings:
        config["source_cases"] = settings["source_cases"]
    if "benchmarks" in settings:
        config["benchmarks"] = list(settings["benchmarks"])
    if "profile" in settings:
        config["profile"] = {**config["profile"], **settings["profile"]}
    if "anchors_per_category" in settings:
        config["anchors_per_category"] = settings["anchors_per_category"]

    editor_updates = {}
    for key in ("max_turns", "repair_strategy", "editable_layers"):
        if key in settings:
            editor_updates[key] = settings[key]
    if "outer_layers" in settings:
        editor_updates["editable_layers"] = list(settings["outer_layers"])
    if "shared_gpu_memory_utilization" in settings:
        config["editor"]["serving"]["gpu_memory_utilization"] = settings["shared_gpu_memory_utilization"]
    config["editor"].update(editor_updates)

    if "seconds" in settings:
        config["inner"]["seconds"] = settings["seconds"]
    if "outer_generation_target" in settings:
        config["outer"]["target_generation"] = settings["outer_generation_target"]
    if "max_waves" in settings:
        config["outer"]["max_waves"] = settings["max_waves"]
    if "max_attempts_per_generation" in settings:
        config["outer"]["max_attempts_per_generation"] = settings["max_attempts_per_generation"]

    for key in (
        "e0_profile", "e0_gate_profile", "target_evaluation", "target_batch_size",
        "target_max_tokens", "target_thinking_tokens", "target_prompt_suffix", "fixed_editor_seeds",
        "replays_per_benchmark", "outer_layers", "seed_root",
    ):
        if key in settings:
            config[key] = settings[key]

    target_name = settings.get("target_name", "qwen38-27b")
    if target_name not in config["targets"]:
        raise ValueError(f"Unknown target in R^3 variant: {target_name!r}")
    target = config["targets"][target_name]
    if "target_editable_layers" in settings:
        target["editable_layers"] = list(settings["target_editable_layers"])
    if "target_rank" in settings:
        target["rank"] = settings["target_rank"]
    if "target_frobenius_fraction" in settings:
        target["frobenius_fraction"] = settings["target_frobenius_fraction"]
    if "capture_device" in settings:
        target["capture_device"] = settings["capture_device"]
    if "shared_gpu_memory_utilization" in settings:
        target["serving"]["gpu_memory_utilization"] = settings["shared_gpu_memory_utilization"]
    config["active_targets"] = [target_name]
    config["baseline_gate"]["sessions"] = len(config["benchmarks"]) * len(config["fixed_editor_seeds"])
    return config, identity

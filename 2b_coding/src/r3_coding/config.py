"""Pin one evaluation profile for the baseline and every paired candidate."""

import hashlib
import json
from pathlib import Path

from r3_coding.storage import read_json


CHOICE = Path("study_variant.json")
VARIANTS = Path("configs/variants.json")
FIXED_VARIANT = "serial_3072_2b_lean"
BATCHED_VARIANT = "continuous_3072_2b_lean"


def _definition(package, name):
    variants = read_json(package / VARIANTS)
    if name not in variants:
        raise ValueError(f"Unknown coding study variant: {name}")
    settings = variants[name]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return settings, {"name": name, "settings_sha256": digest}


def prepare(run, variant=FIXED_VARIANT):
    from r3_coding.evaluation.runner import PACKAGE_ROOT, snapshot_files

    _, identity = _definition(PACKAGE_ROOT, variant)
    snapshot_files(run / CHOICE, identity)


def config_for(run, package, original):
    config = read_json(package / original)
    choice = read_json(run / CHOICE)
    settings, identity = _definition(package, choice["name"])
    if choice != identity:
        raise ValueError("The frozen coding baseline settings changed")
    config["editor"].update(
        max_turns=settings["max_turns"], repair_strategy=settings["repair_strategy"],
    )
    config["inner"]["seconds"] = settings["seconds"]
    for key in ("e0_profile", "e0_gate_profile", "target_evaluation", "target_batch_size",
                "target_max_tokens", "fixed_editor_seeds"):
        config[key] = settings[key]
    config["targets"]["qwen35-2b"]["editable_layers"] = settings["editable_layers"]
    return config, identity

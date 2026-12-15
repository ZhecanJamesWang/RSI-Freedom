"""Load the frozen fixed-batch baseline settings."""

import hashlib
import json
from pathlib import Path

from r3_math.storage import read_json


CHOICE = Path("study_variant.json")
VARIANTS = Path("configs/variants.json")
FIXED_VARIANT = "static_batch_64_3072_2b_lean"


def _definition(package):
    settings = read_json(package / VARIANTS)[FIXED_VARIANT]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return settings, {"name": FIXED_VARIANT, "settings_sha256": digest}


def prepare(run):
    from r3_math.evaluation.runner import PACKAGE_ROOT, snapshot_files

    _, identity = _definition(PACKAGE_ROOT)
    snapshot_files(run / CHOICE, identity)


def config_for(run, package, original):
    config = read_json(package / original)
    settings, identity = _definition(package)
    if read_json(run / CHOICE) != identity:
        raise ValueError("The frozen fixed-batch baseline settings changed")
    config["editor"].update(
        max_turns=settings["max_turns"], repair_strategy=settings["repair_strategy"],
    )
    config["inner"]["seconds"] = settings["seconds"]
    for key in ("e0_profile", "e0_gate_profile", "target_evaluation", "target_batch_size",
                "target_max_tokens", "fixed_editor_seeds"):
        config[key] = settings[key]
    config["targets"]["qwen35-2b"]["editable_layers"] = settings["editable_layers"]
    return config, identity

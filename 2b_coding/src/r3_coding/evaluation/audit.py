"""Check each served target adapter independently of the editor's factor-norm calculation."""

import math

from r3_coding.evaluation.runner import digest
from r3_coding.storage import atomic_json, read_json


def audit_patch(checkpoint, result, receipt):
    if result.factors is None:
        if result.adapter is not None or result.transcript["submitted"]:
            raise ValueError("A session without factors cannot have a submitted adapter")
        atomic_json(receipt, {"passed": True, "submitted": False})
        return

    import torch
    from safetensors.torch import load_file

    from r3_coding.self_edit.parameters import ParameterStore

    allowed = {f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in (15, 19, 23)}
    if not result.factors or not result.factors.keys() <= allowed or not result.transcript["submitted"]:
        raise ValueError("Invalid target patch scope")
    store = ParameterStore(checkpoint, allow_float32=True)
    weights = result.adapter / "adapter_model.safetensors"
    served = load_file(str(weights))
    config = read_json(result.adapter / "adapter_config.json")
    rank = config["r"]
    if (rank != config["lora_alpha"] or not 1 <= rank <= 16
            or any(config.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out"))):
        raise ValueError("Expected a scale-one adapter of rank at most 16")
    seen, checks = set(), {}
    for name, (b, a) in result.factors.items():
        prefix = "base_model.model." + name.removesuffix(".weight")
        left_key, right_key = prefix + ".lora_B.weight", prefix + ".lora_A.weight"
        left, right = served[left_key], served[right_key]
        seen.update((left_key, right_key))
        r = b.shape[1]
        if (left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16
                or left.shape != (2048, rank) or right.shape != (rank, 6144)
                or not torch.equal(left[:, :r], torch.as_tensor(b).bfloat16())
                or not torch.equal(right[:r], torch.as_tensor(a).bfloat16())
                or torch.count_nonzero(left[:, r:]) or torch.count_nonzero(right[r:])):
            raise ValueError(f"Served factors differ from the submission for {name}")
        # Form the dense BF16 update in tiles and accumulate both squared norms in FP64.
        delta_squared = sum(float((block.double() @ right.double()).square().sum()) for block in left.split(128))
        entry = store.metadata[name]
        base_squared = sum(float(store.read_tile(name, i, dtype=torch.float64).square().sum())
                           for i in range(0, entry["shape"][0], entry["tile_rows"]))
        relative = math.sqrt(delta_squared / base_squared)
        if relative > 0.1000001 or not math.isclose(relative, result.rel_norms[name], rel_tol=1e-7, abs_tol=1e-10):
            raise ValueError(f"Invalid served patch norm for {name}")
        checks[name] = {"relative_norm": relative, "factor_rank": r}
    if seen != set(served):
        raise ValueError("The served adapter contains extra tensors")
    atomic_json(receipt, {"passed": True, "submitted": True, "matrices": checks, "adapter_sha256": digest(weights)})

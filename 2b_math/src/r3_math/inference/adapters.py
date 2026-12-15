"""Write composed down-projection edits as one scale-one BF16 PEFT adapter."""
from pathlib import Path
import re

from ..self_edit.edits import compose
from ..session.protocol import PROTOCOL
from ..storage import atomic_json


def write_adapter(cache, directory, edits):
    """Serialize already validated constituent edits, padding narrower layers with zeros."""
    import torch
    from safetensors.torch import save_file

    names = sorted({name for edit in edits for name in edit})
    if not names or any(not re.fullmatch(PROTOCOL.editable, name) for name in names):
        raise ValueError("expected at least one eligible down projection")
    ranks = {name: sum(edit[name][0].shape[1] for edit in edits if name in edit) for name in names}
    rank = max(ranks.values())
    if rank > 256 or min(ranks.values()) < 1:
        raise ValueError("composed adapter rank must lie in 1..256")
    tensors = {}
    for name in names:
        # Compose one matrix at a time. The core sums edits by concatenating the factors.
        b, a = compose([{name: edit[name]} for edit in edits if name in edit])[name]
        a, b = torch.from_numpy(a).bfloat16(), torch.from_numpy(b).bfloat16()
        padding = rank - ranks[name]
        if padding:
            a = torch.nn.functional.pad(a, (0, 0, 0, padding))
            b = torch.nn.functional.pad(b, (0, padding))
        prefix = "base_model.model." + name.removesuffix(".weight")
        tensors[prefix + ".lora_A.weight"] = a.contiguous()
        tensors[prefix + ".lora_B.weight"] = b.contiguous()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    weights = directory / "adapter_model.safetensors"
    save_file(tensors, str(weights))
    atomic_json(directory / "adapter_config.json", {
        "base_model_name_or_path": str(cache), "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": rank, "lora_alpha": rank, "target_modules": ["down_proj"],
        "layers_to_transform": sorted(int(name.split(".")[-4]) for name in names),
        "layers_pattern": "layers", "bias": "none", "lora_dropout": 0.0, "inference_mode": True,
    })
    return weights.stat().st_size

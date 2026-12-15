"""Shared session settings for evaluation and self-editing."""
from dataclasses import dataclass

OUTPUT_CAP = 4000       # printed characters per tool call
CALL_SECONDS = 120      # session computation per call, excluding evaluator calls
MAX_TURNS = 30          # inner session replies; the outer finalizer supplies its own cap
REPLY_TOKENS = 8192     # total tokens per reply, including reasoning
THINKING_TOKENS = 4096  # reasoning tokens per reply

# WeightBench revision every instance is built and scored with.
WEIGHTBENCH_COMMIT = "8b6c71790a189a5f3482e10f3c270d0d74dd2723"


@dataclass(frozen=True)
class Protocol:
    model: str = "Qwen/Qwen3.8-27B"
    outer_rollouts: int = 16
    # The matrices a self-edit may change: every block's MLP output projection (5120 x 17408).
    editable: str = r"model\.language_model\.layers\.\d+\.mlp\.down_proj\.weight"
    editable_words: str = ("the 64 MLP output matrices, `model.language_model.layers.<i>.mlp.down_proj.weight` "
                           "(5120 x 17408)")
    max_rank: int = 64
    max_rel_norm: float = 0.1
    forward_conversations: int = 8  # per outer `forward` call
    capture_conversations: int = 2  # per outer `forward` call with `capture`
    capture_layers: int = 4
    max_retention_drop: float = 0.05
    seed: int = 20261126            # proposal sampling seed


PROTOCOL = Protocol()

"""Limits for model requests and the isolated numerical tool."""

from dataclasses import dataclass


OUTPUT_CAP = 4000
CALL_SECONDS = 120
REPLY_TOKENS = 8192
THINKING_TOKENS = 4096


@dataclass(frozen=True)
class Protocol:
    model: str = "Qwen/Qwen3.8-27B"
    editable: str = r"model\.language_model\.layers\.\d+\.mlp\.down_proj\.weight"
    max_rank: int = 64
    max_rel_norm: float = 0.1
    capture_conversations: int = 2
    capture_layers: int = 4
    seed: int = 20261209


PROTOCOL = Protocol()

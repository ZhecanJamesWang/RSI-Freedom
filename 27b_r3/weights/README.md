# R³ Same-Model 27B Editor Weights

These weights come from the same-model 27B-on-27B evolution loop on `MATH-Hard` and `BBH` (`qwen38_27b_nothink_concise_math_hard_bbh`, Section 4.3 of the paper). The editor starts from `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

Run `E0` with the base checkpoint. For `E1`–`E3`, start from that checkpoint and load the single cumulative LoRA adapter for the generation you want. Each adapter incorporates all accepted updates through its generation (`mlp.down_proj`, `bfloat16`, scale-1 `lora_alpha == r`). The vLLM settings in the [repository README](../../README.md#base-checkpoints--retained-editor-weights) support all ranks.

| Generation | Adapter | Editor layers (zero-based) | LoRA rank |
| --- | --- | --- | ---: |
| `E0` | Base checkpoint | — | — |
| `E1` | [`e1`](e1/) | `0, 31, 63` | 2 |
| `E2` | [`e2`](e2/) | `0, 31, 63` | 3 |
| `E3` | [`e3`](e3/) | `0, 31, 63` | 4 |

The [manifest](manifest.json) records the base revision, preset SHA-256, and exact file hashes. Each adapter configuration uses the published base model ID (`Qwen/Qwen3.8-27B`).

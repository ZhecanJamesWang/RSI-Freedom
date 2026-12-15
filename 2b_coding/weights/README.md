# R³ 2B Coding Editor Weights

These weights come from the sanitized MBPP development experiment with Qwen3.5-2B as the evaluation target. The editor starts from `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

Run E0 with the frozen base checkpoint. For E1–E4, start from that checkpoint and load the single LoRA adapter for the generation you want. Each adapter includes the accepted updates through its generation. The vLLM settings in the [repository README](../../README.md#base-checkpoints--retained-editor-weights) support all four ranks.

| Generation | Adapter | Editor layers (zero-based) | LoRA rank |
| --- | --- | --- | ---: |
| E0 | Base checkpoint | — | — |
| E1 | [e1](e1/) | 0 | 1 |
| E2 | [e2](e2/) | 0 | 2 |
| E3 | [e3](e3/) | 0 | 3 |
| E4 | [e4](e4/) | 0, 31, 63 | 4 |

The [manifest](manifest.json) gives the checkpoint revision and artifact hashes. The tensor files preserve the original BF16 weights from the paper experiment. Each adapter configuration uses the published base model ID (`Qwen/Qwen3.8-27B`).

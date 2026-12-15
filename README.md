# R³ = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver

[![Project Page](https://img.shields.io/badge/Project_Page-RSI--Freedom-145D80)](https://zhecanjameswang.github.io/RSI-Freedom/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code and retained cumulative editor LoRA weights for **R³ = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver**.

R³ closes a parameter-space recursive self-editing loop using **weight-space programming (WSP)** as a shared interface: a language model (`Qwen3.8-27B`) inspects failure trajectories, proposes low-rank weight patches to MLP output projections (`mlp.down_proj`), evaluates candidate checkpoints by how effectively they repair downstream target neural networks, and passes the retained checkpoint forward to author the next self-edit.

## Repository Structure

| Directory | Paper Section | Experiment | Retained Editor Weights (on `Qwen/Qwen3.8-27B`) |
| --- | --- | --- | --- |
| [`mlp_control/`](mlp_control/) | §4.1 | Four generations of WeightBench control-policy MLP repair (`CartPole`, `MountainCar`, `Pendulum`) | [`E1–E4`](mlp_control/weights/) |
| [`2b_math/`](2b_math/) | §4.2 | Four generations of `Qwen3.5-2B` mathematical reasoning repair (`GSM8K`, `MATH`) | [`E0–E4`](2b_math/weights/) |
| [`2b_coding/`](2b_coding/) | §4.2 | Four generations of `Qwen3.5-2B` Python code-generation repair (`MBPP` sanitized dev & held-out test) | [`E0–E4`](2b_coding/weights/) |
| [`27b_r3/`](27b_r3/) | §4.3 | Same-model three-role self-editing (`Qwen3.8-27B` repairing `Qwen3.8-27B` on `MATH-Hard` and `BBH`), fresh-seed confirmation, and Thinking-mode solver/transfer evaluation | [`E0–E3`](27b_r3/weights/) |
| [`docs/`](docs/) | — | Bilingual project page ([live site](https://zhecanjameswang.github.io/RSI-Freedom/)) | — |

Each experiment directory is an independent, installable Python package with its own `pyproject.toml`, `README.md`, and retained cumulative LoRA weights. All four packages share the same architectural layout for paired selection (`self_edit/`), isolated Python tool execution (`session/`), vLLM serving with dynamic LoRA (`inference/`), and benchmark evaluation (`evaluation/`).

## Base Checkpoints & Retained Editor Weights

All experiments start the editor from the pinned base checkpoints:

| Role | Model | Revision |
| --- | --- | --- |
| Editor (and same-model Target in `27b_r3`) | `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| 2B Target (`2b_math`, `2b_coding`) | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

Every saved adapter under `<experiment>/weights/` is a **single cumulative LoRA adapter** relative to `Qwen/Qwen3.8-27B` (`mlp.down_proj`, `bfloat16`, scale-1 `lora_alpha == r`). To serve any generation with vLLM (`0.19.1`), enable LoRA and allow rank up to 256:

```bash
--enable-lora --max-lora-rank 256 --lora-target-modules down_proj
```

## Quick Start

All experiments require Linux with CUDA, Python 3.12, vLLM `0.19.1`, `util-linux` (`unshare`), and `libseccomp.so.2` for isolated Python diagnostic execution. Follow the setup instructions in each experiment's README:

- Control-policy MLP loop (§4.1): [`mlp_control/README.md`](mlp_control/README.md)
- 2B Math repair loop (§4.2): [`2b_math/README.md`](2b_math/README.md)
- 2B Code repair loop (§4.2): [`2b_coding/README.md`](2b_coding/README.md)
- Same-model 27B-on-27B R³ loop (§4.3): [`27b_r3/README.md`](27b_r3/README.md)

## License

This repository is released under the [MIT License](LICENSE).

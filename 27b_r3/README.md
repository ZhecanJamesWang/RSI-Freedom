# Qwen3.8-27B Same-Model R³ Self-Editing

R³ uses a single `Qwen/Qwen3.8-27B` checkpoint for all three roles—Thinking editor, outer self-editor, and repaired target—sharing one vLLM server with two dynamic LoRA slots. Editable MLP down-projection layers, rank caps, and norm limits for both loops are configured in [r3_variants.json](src/r3/configs/r3_variants.json) (`target_editable_layers`, `outer_layers`) and [r3_base.json](src/r3/configs/r3_base.json).

The default preset (`qwen38_27b_nothink_concise_math_hard_bbh`) reproduces Section 4.3 of the paper on `MATH-Hard` (Levels 4–5) and `BBH` with 12 fixed selection sessions (6 seeds per benchmark), 16 disjoint fresh-seed confirmation sessions (8 seeds per benchmark), and Thinking-mode / short-budget direct L0 evaluation on 200 problems per benchmark.

## Run the loop

Use Python 3.12 and Linux with CUDA, vLLM `0.19.1`, `unshare`, and `libseccomp.so.2`. From `27b_r3/`, install the package with its model and data dependencies:

```bash
python -m pip install -e '.[model,data]'
```

Set `PROJECT` to a local project directory and place the pinned checkpoint under it:

| Checkpoint | Path relative to `PROJECT` |
| --- | --- |
| `Qwen/Qwen3.8-27B` editor and target | `data/models/qwen38/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |

Set `RAW_BENCHMARKS` to the directory for the pinned public benchmark sources. Omit `--fetch` if the source files are already present.

```bash
VARIANT=qwen38_27b_nothink_concise_math_hard_bbh
r3-data prepare --sources "$RAW_BENCHMARKS" --fetch \
  --benchmarks math_hard bbh \
  --output "$PROJECT/data/r3/cases.json"
r3 baseline --run "$PROJECT/e0" --variant "$VARIANT"
r3 evolve --run "$PROJECT/r3" --baseline "$PROJECT/e0"
```

The baseline freezes the preset and evaluates `E0` on six fixed editor seeds per benchmark (12 paired sessions). Evolution inherits the frozen preset, admits three distinct candidates per wave from up to 16 proposals, and promotes on strict improvement in mean WeightBench v3 score. Keep both run directories directly under `PROJECT` and rerun the same command to resume.

See `$PROJECT/e0/results/gate.json` for the baseline summary, `$PROJECT/r3/output/lineage.json` for per-wave elections, and `$PROJECT/r3/index.json` for per-generation scores.

## Confirmation and direct-accuracy evaluation

Run independent fresh-seed confirmation (`confirm`) and direct Thinking-mode / short-budget solver evaluation (`transfer solver`) on the retained checkpoints:

```bash
# 16 disjoint fresh-seed sessions (8 seeds per benchmark, Table 1)
r3 confirm --run "$PROJECT/r3" --output "$PROJECT/confirm" --seeds-per-benchmark 8

# Direct L0 accuracy in Thinking mode (2,048 reasoning / 4,096 total) and Short mode
r3 transfer solver --run "$PROJECT/r3" --output "$PROJECT/solver" \
  --thinking-tokens 2048 --max-tokens 4096
```

Use `r3 probe` and `r3 check-determinism` to verify target calibration and zero-delta LoRA determinism before launching a baseline.

## Retained editor weights

Run `E0` with the pinned `Qwen/Qwen3.8-27B` checkpoint. For `E1`–`E3`, load the corresponding [cumulative LoRA adapter](weights/) directly on that checkpoint (`--enable-lora --max-lora-rank 256`).

## Source layout

The experiment code lives in `src/r3/`.

| Path | Responsibility |
| --- | --- |
| `experiment.py` | Run the E0 baseline, paired evolution, confirmation, and transfer |
| `config.py` | Load and freeze a named study preset |
| `evaluation/` | Prepare cases, score sessions, and evaluate accepted editors |
| `inference/` | Share the vLLM server, batch target requests, and manage LoRA slots |
| `self_edit/` | Generate proposals, capture activations, and track accepted edits |
| `session/` | Run diagnostic tools in an isolated Python process |

## License

Licensed under the [MIT License](../LICENSE).

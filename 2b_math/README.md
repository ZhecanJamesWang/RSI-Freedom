# Qwen3.5-2B math editing

The loop starts from a Qwen3.8-27B editor and measures its ability to repair failures in Qwen3.5-2B on GSM8K and MATH. It uses six fixed seeds per benchmark for 12 paired WeightBench v3 scores. Anchor cases help measure whether patches preserve correct behavior. A candidate advances when its mean score improves on the parent's score, up to E4.

Editable MLP down-projection layers, rank caps, and norm limits are configured in [r3_math.json](src/r3_math/configs/r3_math.json) (`editor.editable_layers`) and [variants.json](src/r3_math/configs/variants.json) (`editable_layers`).

## Run the loop

Use Python 3.12 and Linux with CUDA, vLLM 0.19.1, `unshare`, and `libseccomp.so.2`. From `2b_math/`, install the package with its model and data dependencies.

```bash
python -m pip install -e '.[model,data]'
```

Set `PROJECT` to a local project directory. Place the two pinned checkpoints under it.

| Checkpoint | Path relative to `PROJECT` |
| --- | --- |
| `Qwen/Qwen3.8-27B` editor | `data/models/qwen38/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| `Qwen/Qwen3.5-2B` target | `data/models/qwen35-2b/15852e8c16360a2fea060d615a32b45270f8a8fc` |

Set `RAW_BENCHMARKS` to a local directory containing the pinned GSM8K, MATH, and anchor source files. Add `--fetch` to the preparation command to download missing sources.

```bash
r3-math-data prepare --sources "$RAW_BENCHMARKS" \
  --output "$PROJECT/data/r3_math/cases.json"
r3-math baseline --run "$PROJECT/e0"
r3-math evolve --run "$PROJECT/math" --baseline "$PROJECT/e0"
```

Read `$PROJECT/math/index.json` for the per-generation and per-benchmark scores.

## Retained editor weights

Run E0 with the pinned Qwen3.8-27B checkpoint. For E1–E4, load the corresponding [cumulative LoRA adapter](weights/) directly on that checkpoint.

## Source layout

All experiment code lives in `src/r3_math/`.

| Path | Responsibility |
| --- | --- |
| `experiment.py` | Run the E0 baseline and paired evolution loop |
| `config.py` | Load the pinned study and model configuration |
| `evaluation/` | Prepare benchmark cases and score fixed math sessions and anchors |
| `inference/` | Run vLLM and load LoRA adapters |
| `self_edit/` | Generate weight proposals and track accepted edits |
| `session/` | Run diagnostic tools in an isolated Python process |

## License

Licensed under the [MIT License](../LICENSE).

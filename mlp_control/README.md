# WeightBench MLP control experiment

The loop scores Qwen3.8-27B, proposes MLP weight edits from the parent's failed sessions, scores the resulting models on the same cases, and carries the best model into the next round. The paper experiment uses 120 WeightBench cases, with 40 cases from each of three control tasks.

## Run the loop

Use Python 3.12 and a Linux system with CUDA, vLLM 0.19.1, `util-linux` (`unshare`), and `libseccomp.so.2`. Model-generated Python runs in a private numerical worker.

From `mlp_control/`, install the package and pinned WeightBench dependency.

```bash
python -m pip install -e '.[model]'
python -m pip install 'git+https://github.com/Aayush-Marasini/WeightBench.git@8b6c71790a189a5f3482e10f3c270d0d74dd2723'
```

Set `MODEL_DIR` to a local `Qwen/Qwen3.8-27B` checkpoint. The paper experiment used revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. Build the bundled WeightBench cases and start the loop.

```bash
r3-control-data prepare --cache-dir data/instances --workers 4
r3-control loop --model-dir "$MODEL_DIR" --cache-dir data/instances --output outputs/replay \
  --rounds 4 --proposals 8 --min-candidates 3 --proposal-workers 2
```

Edit the `cases` array in [weightbench_cases.json](src/r3_control/configs/weightbench_cases.json) to add, remove, or replace cases. Each entry is `[task_id, level, seed]`. For a separate JSON file with the same format, pass `--selection path/to/cases.json` to both `r3-control-data prepare` and `r3-control loop`.

The runner starts vLLM on loopback. To reuse a local service, pass `--endpoint http://127.0.0.1:8000/v1`. The service must use the same checkpoint, the bundled context settings and dynamic LoRA through rank 256. The service and runner share the checkpoint and adapter paths.

Editable editor parameters and proposal limits are configured in [proposal.json](src/r3_control/configs/proposal.json) (`editable_parameters`). Each proposal reads saved failed trajectories, and its last model turn includes the submit instruction. The runner checks effective BF16 edits for uniqueness and uses the same questions and per-question sampling seeds for all candidates. The parent survives a tie. Failures on this case set provide replay feedback. The mean score over the set determines which candidate advances.

`index.json` lists each round's scores and surviving candidate. Native logs live under the round's proposal and evaluation directories. `models/` holds incremental edits and cumulative LoRA adapters. Reuse the same output directory and inputs to resume. The order of cases in the selection file can change.

## Retained editor weights

The cumulative LoRA adapters are available for [E1](weights/e1/), [E2](weights/e2/), [E3](weights/e3/), and [E4](weights/e4/). Load the adapter for the desired generation on the Qwen3.8-27B checkpoint specified above. For vLLM, enable LoRA and set `--max-lora-rank 256` to support all four adapters.

## Source layout

All experiment code lives in `src/r3_control/`.

| Path | Responsibility |
| --- | --- |
| `experiment.py` | Run each round, rank candidates and select the next parent |
| `evaluation/` | Build the selected WeightBench cases and score each candidate |
| `self_edit/` | Select failed sessions, generate patches and retain the model lineage |
| `session/` | Shared prompts, tool calls and isolated Python execution |
| `inference/` | Run vLLM and load LoRA adapters |
| `configs/` | Bundled case list, serving settings and proposal policy |

Licensed under the [MIT License](../LICENSE).

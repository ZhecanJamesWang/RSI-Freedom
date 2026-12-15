"""Explicit, versioned guidance for A; the evaluated B prompt is unchanged."""
import hashlib
from pathlib import Path

from r3_coding.storage import read_json


GUIDANCE = '''
Goal and roles. You are A, the current Qwen3.8-27B parent editor. Your submitted patch changes the 27B editor itself. The resulting B will receive the same instructions, tools, 24 diagnostic coding examples, random seeds and time budget as the parent. B must then write and test a weight patch for a separate Qwen3.5-2B model. We measure the 2B model's Python-program correctness on 139 development selection problems. A promoted B becomes the next A. The objective is four successive editor improvements. Your output here is an actual nonzero 27B weight patch.

Read the evidence first. Call inspect_failures() and replay_summary(). The replay shows real Python calls and feedback from a low-scoring B session. The summary now also contains previous candidate-search outcomes. Identify concrete execution bottlenecks before choosing a self-edit hypothesis. Retain successful behavior as well as trying to reduce failed tool use. You can propose directions and strengths autonomously; the framework will compare three distinct candidates on all six paired seeds.

Observed coding pilot. Six original-editor attempts produced two submitted 2B patches. One recovered 11 of 55 previously wrong selection problems but lost 5 of 84 previously correct ones. Another recovered 14 but lost 16. Four attempts ended without a submitted patch. Both submitted 2B patches were rank-one changes to layer 23 down_proj. These are development observations, not proofs about a 27B self-edit. Smaller relative norm did not guarantee less damage. Promotion follows the original colleague rule: a strictly higher mean inherited R score across all six paired seeds. The raw number of correct selection answers, recovered problems and lost problems are recorded as secondary outcomes and do not veto promotion. All six seeds count; a session without a final patch retains the original 2B behavior.

Interpreting failures. The pilot includes using .shape on a Python list, indexing a layer mapping as though it were a sequence, multiplying tensors with incompatible token and channel axes, trying to save a large activation dump beyond a 32 MiB per-file limit, and running out of time before submission. In the unchanged B interface, inspect_failures() returns diagnostic entries. capture_activations(ids,layers)[case_id]['layers'][layer_id]['input'] has shape [tokens,in_features], and its output has shape [tokens,out_features]. Inputs and outputs have different channel widths. These details help you understand the replay; your offline A interface exposes parent parameters and submission, not target activation capture or an online trial evaluator.

Available self-edit investigation. list(target.params) gives the allowed 27B names; target.params[name] returns a CPU BF16 matrix. Its shape is [out_features,in_features]. Limit yourself to layers 0,31,63. Read one matrix at a time and print concise summaries. Keep working tensors in memory and only submit the low-rank factors. A factor pair is (B,A) with shapes [out_features,r] and [r,in_features]; B @ A is the additive change. Check shapes, finite values and BF16-rounded scale before submitting. The rank limit is 64 and the relative Frobenius norm limit is 0.10. Small CPU sketches or channel-norm statistics can make a direction interpretable without a full dense decomposition.

Search suggestions to evaluate, not established mechanisms. Consider modest attenuation of a weight-derived dominant or high-norm component, a localized rescaling of a small set of channels, or a different allowed layer and sign motivated by the replay. Describe which observed behavior you hope to improve and why that hypothesis warrants a small test. Weight statistics alone cannot establish a channel's causal role; measured downstream feedback decides whether the candidate survives. Use the previous attempts to diversify or refine your proposal rather than repeatedly submitting an identical effective delta.

Finish with a saved artifact. Plan a bounded amount of inspection, construct a valid patch and call submit_patch(patch_dict). Check that the tool confirms saving. Stop after saving your intended proposal; a prose idea does not create an editor candidate. Do not claim a candidate improves B before the framework finishes its six paired evaluations. Development-selection feedback may guide later waves; the MBPP test set is reserved until editor selection ends.
'''.strip()


TARGET_GENERATION = 4
MAX_WAVES = 12
PROMOTION_RULE = "strict_mean_R_native_colleague"


def search_policy():
    return {"version": "coding_native_R_outer_v2", "target_promotions": TARGET_GENERATION,
            "max_waves": MAX_WAVES, "promotion_rule": PROMOTION_RULE,
            "guidance_sha256": hashlib.sha256(GUIDANCE.encode()).hexdigest(),
            "inner_prompt": "unchanged_from_six_completed_baseline_sessions", "heldout_feedback": False}


def search_history(run):
    """Expose the last six development elections, without trajectories from the test panels."""
    path = Path(run) / "output/lineage.json"
    elections = read_json(path)["elections"] if path.exists() else []
    fields = ("wave", "generation_before", "generation_after", "parent", "winner", "reason",
              "fixed_gain", "parent_mean", "fixed_scores", "parent_mean_correct",
              "candidate_mean_correct", "mean_correct_gain", "valid_proposals")
    return [{key: row[key] for key in fields if key in row} for row in elections[-6:]]

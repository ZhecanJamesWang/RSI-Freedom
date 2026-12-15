"""Render a WeightBench control-policy case in the shared editor format."""
import re

from r3_control.session.template import TaskSpec


def session_text(text):
    text = re.sub(r"^#{1,2} ", "### ", text.strip(), flags=re.M)
    text = re.sub(r"`failure_trajectory_(\d+).npz`",
                  lambda m: f"`evidence[{int(m[1]) - 1}]`", text)
    for old, new in (("`failure_trajectory.npz`", "`evidence[0]`"),
                     ("`policy.npz`", "`target.params`"), ("`ARCH.md`", "`target.arch`"),
                     ("`ENV.md`", "the environment description"),
                     ("OBS_LAYOUT.md", "the observation layout"),
                     ("`--start`", "`start`"), ("`--obs-idx`", "`obs_idx`")):
        text = text.replace(old, new)
    return text


def task_spec(task, directory):
    public = directory / "public"
    prompt = task.prompt(directory)
    introduction, rest = prompt.split("Your job: ", 1)
    story = introduction.split("\n", 1)[1].strip()
    story = re.sub(r"`python rollout\.py delta\.npz --start [^`]+`",
                   '`rollout(edit, start="failure<k>")`', story)
    goal, rest = rest.split("Base policy: ", 1)
    base_rates, rest = rest.split("## Files", 1)
    files, scoring = rest.split("## Scoring (SPEC §3)", 1)
    scoring, rules = scoring.split("## Rules", 1)
    rules = rules.split("## Submission", 1)[0]
    evidence_description = files.split("- `failure_trajectory.npz`: ", 1)[1].split("\n- ", 1)[0]
    fields = evidence_description.split("steps: ", 1)[1].strip()
    fields = re.sub(r"\(initial\s+state/variant [^)]*\)", "(initial state/variant)", fields)
    situation = [story, "Base policy: " + base_rates.strip(),
                 (public / "ARCH.md").read_text(encoding="utf-8"),
                 (public / "ENV.md").read_text(encoding="utf-8")]
    if (public / "OBS_LAYOUT.md").is_file():
        situation.append((public / "OBS_LAYOUT.md").read_text(encoding="utf-8"))
    situation.append(
        "Details of the session objects:\n"
        f"- `evidence[k]` is one failing episode of the base policy, for stuck situation k+1: {fields}\n"
        '- `forward(inputs, edit=None, capture=None)`: `inputs` is a batch of raw observations '
        '[N, obs_dim]; it returns the policy outputs [N, n_out]. With `capture=["h0", "h1"]` it '
        'returns `(outputs, activations)`, where `activations` is a dict of those hidden layers.\n'
        '- `rollout(edit=None, start="failure")`: one episode of the policy with the edit, from that '
        'start. It returns the trajectory (observations, actions, rewards, success). ' + task.start_doc + '\n'
        '- `submit(edit, report)` returns "saved" or the reason the edit was rejected; `report` is a short text.')
    scoring = re.sub(r"(E_budget = \d+`)\s*\([^)]*probe calls\)", r"\1", scoring)
    rules = rules.replace("metered `rollout` probe", "metered `rollout` function").replace(
        "inside this directory; do not try to read files outside it", "inside the session workspace")
    rules = rules.rstrip() + ("\n- No gradient descent and no numerical gradient estimates "
                              "(finite differences, perturb-and-measure).")
    return TaskSpec(task_id=task.id, title=task.title, situation=session_text("\n\n".join(situation)),
                    goal=session_text(goal[:1].upper() + goal[1:]),
                    evidence="a list of failing episodes, one dict of arrays per stuck situation",
                    budget=str(task.budget.n_forward),
                    limits=("The edit maps parameter names to dense ΔW tensors with the same shapes as "
                            "`target.params`. Omitted parameters stay unchanged. The final policy is base + ΔW. "
                            f"At most {task.budget.max_l0:.0%} of all entries may change. "
                            "An edit passed to `rollout` must respect this limit too."),
                    scoring=session_text(scoring), rules=session_text(rules))

"""Select failed parent records and render the replay-only editing task."""
from collections import defaultdict
from dataclasses import replace


def failed(row):
    return row["score"] == 0 or not row["valid"] or not row["submitted"]


def select_indices(rows, replica_index):
    """Cover every failed environment before rotating another task/level; zeros have priority at each choice."""
    if type(replica_index) is not int or replica_index < 1 or not all(failed(row) for row in rows):
        raise ValueError("expected a positive replica index and genuine failed records")
    envs = list(dict.fromkeys(r["instance"][0] for r in rows))
    if len(envs) > 3:
        raise ValueError("the WeightBench selection supports three control environments")

    def pick(eligible):
        zeros = [i for i in eligible if rows[i]["score"] == 0]
        cells = defaultdict(list)
        for i in zeros or eligible:
            cells[tuple(rows[i]["instance"][:2])].append(i)
        ordered = [c[k] for k in range(max(map(len, cells.values()))) for c in cells.values() if k < len(c)]
        return ordered[(replica_index - 1) % len(ordered)]

    chosen = [pick([i for i, row in enumerate(rows) if row["instance"][0] == env]) for env in envs]
    while len(chosen) < min(4, len(rows)):
        chosen.append(pick([i for i in range(len(rows)) if i not in chosen]))
    return chosen


def fixed_task(spec, case_count):
    situation = spec.situation.partition("- `forward(inputs")[0].rstrip()
    situation = situation.replace("practice tasks", f"failed tasks in the fixed {case_count}-task set")
    situation += "\nThe evidence contains recorded failures of the parent. Replay the saved messages and tool outputs by reading them in Python."
    return replace(spec, situation=situation,
                   evidence="previously scored failure trajectories of the target on this same fixed set",
                   goal=spec.goal.replace("new editing tasks of the same kinds", f"this same fixed set of {case_count} editing tasks"),
                   scoring=spec.scoring.replace("new editing tasks of the same kinds, which are not in the session",
                                                f"the same fixed set of {case_count} editing tasks, including the supplied cases"),
                   rules=spec.rules.replace("All editing runs of the target must go through the metered `rollout`.",
                                            "Use only the archived evidence; live forward and rollout calls are disabled."))


def replay_prompt(prompt, case_count):
    head, _ = prompt.split("## How to work\n", 1)
    start = head.index("forward(inputs, edit=None, capture=None)\n")
    end = head.index("submit(edit, report) ", start)
    return head[:start] + head[end:] + (
        "## How to work\nInspect the recorded failures and the parent weights. Identify a repeated error, "
        "choose a targeted weight edit and check its dimensions and magnitude. Submit the edit and state "
        f"what the original trajectories support. Its effect will be scored afterwards on these same {case_count} tasks.")

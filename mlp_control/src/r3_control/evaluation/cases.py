"""Prepare selected WeightBench control cases and read their native editing scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

from r3_control.config import WEIGHTBENCH_CASES


CONTROL_TASKS = ("TR02-CTRL-002", "TR02-CTRL-003", "TR02-CTRL-004")


def case_key(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or value[0] not in CONTROL_TASKS
            or any(type(number) is not int or number < 0 for number in value[1:])):
        raise ValueError(f"Invalid WeightBench case: {value!r}")
    return tuple(value)


def load_cases(path):
    """Read a nonempty selection of unique WeightBench control cases in the supplied order."""
    selection = json.loads(Path(path).read_bytes())
    if not isinstance(selection.get("cases"), list):
        raise ValueError("Expected a selection JSON with a cases array")
    cases = [case_key(row) for row in selection["cases"]]
    if len(set(cases)) != len(cases):
        raise ValueError("Selection contains duplicate cases")
    if not cases:
        raise ValueError("Select at least one WeightBench control case")
    return cases


def prepare(cache_dir, cases, workers=1):
    """Build missing cases at their exact seeds using the benchmark's atomic cache."""
    from r3_control.evaluation.instances import ensure_instance

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    def build(case):
        return ensure_instance(Path(cache_dir), *case)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(build, cases))


def read_score(path, case, model_alias):
    from r3_control.inference.client import request_seed, sampling_seed

    record = json.loads(gzip.decompress(path.read_bytes()))
    outcome = record["outcome"]
    seed = sampling_seed(case, 0)
    if (case_key(record["instance"]) != case or record["model"] != model_alias
            or record["repeat"] != 0 or record["sampling_seed"] != seed):
        raise ValueError(f"Native model, repeat or sampling seed differs for {case}")
    replies = record["response_metadata"]
    if (type(outcome["turns"]) is not int or not 0 <= outcome["turns"] <= 30
            or len(replies) != outcome["turns"] or not 0 <= outcome["details"]["E"] <= 50):
        raise ValueError(f"Invalid inner-session turn or rollout count for {case}")
    for i, reply in enumerate(replies):
        if (reply["request_index"] != i or reply["request_seed"] != request_seed(seed, i)
                or reply.get("served_model", model_alias) != model_alias):
            raise ValueError(f"Invalid model or sampling receipt on turn {i} of {case}")
    system, user = record["messages"][:2]
    if (system["role"], user["role"]) != ("system", "user"):
        raise ValueError(f"Missing initial editing prompts for {case}")
    score = outcome["score"]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid native score for {case}")
    if type(outcome["valid"]) is not bool or type(outcome["submitted"]) is not bool:
        raise ValueError(f"Invalid native outcome for {case}")
    return {"case": list(case), "score": score}


def load_scores(path, cases, *, model_alias):
    """Read one model's complete set of native R0 trajectories in the supplied case order."""
    path = Path(path)
    cases = [case_key(c) for c in cases]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Expected a nonempty unique case list")
    files = [path / f"{task}-L{level}-S{seed}-R0.json.gz" for task, level, seed in cases]
    if set(path.glob("*.json.gz")) != set(files):
        raise ValueError(f"Missing or extra native trajectories in {path}")
    return [read_score(file, case, model_alias) for file, case in zip(files, cases)]


def mean_score(rows):
    """Use every selected native score, including unsuccessful sessions."""
    return fmean(row["score"] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("prepare", help="Build the cases in the supplied selection")
    cmd.add_argument("--selection", type=Path, default=WEIGHTBENCH_CASES)
    cmd.add_argument("--cache-dir", type=Path, required=True)
    cmd.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = load_cases(args.selection)
    paths = prepare(args.cache_dir, cases, workers=args.workers)
    print(f"Prepared {len(paths)} WeightBench cases.")


if __name__ == "__main__":
    main()

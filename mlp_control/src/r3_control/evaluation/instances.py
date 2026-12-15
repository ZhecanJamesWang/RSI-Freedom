"""Build each WeightBench instance once and publish it atomically for all evaluators."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from r3_control.session.protocol import WEIGHTBENCH_COMMIT


class SeedRejected(RuntimeError):
    """The pinned WeightBench builder rejected its freshly trained policy."""


def rejection_reason(staging):
    # In the pinned builder only the FlawValidationError handler writes this file.
    report_file = staging / "private" / "knob_validation.json"
    if not report_file.is_file():
        return None
    report = json.loads(report_file.read_text(encoding="utf-8"))
    problems = report.get("problems")
    if report.get("ok") is False and isinstance(problems, list) and problems and all(
        isinstance(problem, str) for problem in problems
    ):
        return "FlawValidationError: TR02-CTRL knob build validation failed: " + "; ".join(problems)
    return None


def instance_path(cache_dir: Path, task_id: str, level: int, seed: int) -> Path:
    return Path(cache_dir).resolve() / WEIGHTBENCH_COMMIT / f"{task_id}-L{level}-S{seed}"


def ensure_instance(cache_dir: Path, task_id: str, level: int, seed: int) -> Path:
    from filelock import FileLock
    from weightbench.task import load_all

    load_all()[task_id]().at_level(level)
    path = instance_path(cache_dir, task_id, level, seed)
    root = path.parent
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(path) + ".lock"):
        if not path.exists():
            staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=root))
            try:
                subprocess.run([sys.executable, "-m", "r3_control.evaluation.instances",
                                str(staging), task_id, str(level), str(seed)], check=True)
            except subprocess.CalledProcessError as exc:
                reason = rejection_reason(staging)
                if reason:
                    raise SeedRejected(reason) from exc
                raise
            staging.rename(path)
    return path


def build(path, task_id, level, seed):
    from weightbench.task import load_all

    task = load_all()[task_id]().at_level(level)
    start = time.perf_counter()
    task.build(path, seed)
    stats = {"build_seconds": time.perf_counter() - start}
    if sys.platform.startswith("linux"):
        import resource

        # WeightBench performs the full build in its single run_heavy child.
        stats["build_peak_mib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    (path / "build_measurements.json").write_text(json.dumps(stats) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("task_id")
    parser.add_argument("level", type=int)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    build(args.path, args.task_id, args.level, args.seed)

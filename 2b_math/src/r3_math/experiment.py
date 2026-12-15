"""Run the local Qwen math repair experiment."""

import argparse
from pathlib import Path

from r3_math import config
from r3_math.evaluation import baseline
from r3_math.evaluation.runner import FROZEN, GATE, study_from_run
from r3_math.evaluation.tasks import run_tasks
from r3_math.self_edit import runner
from r3_math.storage import lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    baseline_command = commands.add_parser("baseline", help="evaluate the fixed batch-64 E0 baseline")
    baseline_command.add_argument("--run", type=Path, required=True)
    evolve = commands.add_parser("evolve", help="run the paired E0–E4 math cycle")
    evolve.add_argument("--run", type=Path, required=True)
    evolve.add_argument("--baseline", type=Path, required=True, help="completed baseline in the same project")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)

    with lock(run / "experiment.lock"):
        config.prepare(run)
        experiment = study_from_run(run)
        bound_to_baseline = (run / runner.CYCLE_INPUT).is_file()
        if args.command == "baseline":
            if bound_to_baseline:
                raise ValueError("Use a separate run directory for the baseline")
            phase = run_tasks(experiment, lambda: baseline.ready_tasks(experiment), baseline.perform)
        else:
            if (run / GATE).is_file() or ((run / FROZEN).is_file() and not bound_to_baseline):
                raise ValueError("Use a separate run directory for E0–E4")
            runner.bind(run, args.baseline.resolve(strict=True))
            phase = run_tasks(experiment, lambda: runner.workflow_tasks(experiment), runner.perform)
    return 0 if phase in {"passed", "done"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

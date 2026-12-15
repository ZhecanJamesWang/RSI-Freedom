"""Run the local Qwen coding repair experiment."""

import argparse
from pathlib import Path

from r3_coding import config
from r3_coding.evaluation import baseline
from r3_coding.evaluation.runner import FROZEN, GATE, study_from_run
from r3_coding.evaluation.tasks import run_tasks
from r3_coding.inference.leases import reuse_services
from r3_coding.self_edit import runner
from r3_coding.storage import lock, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    baseline_command = commands.add_parser("baseline", help="evaluate the six-seed MBPP E0 baseline")
    baseline_command.add_argument("--target-evaluation", choices=["serial", "continuous"],
                                  help="full scoring with one or eight requests, fixed for this study")
    evolve = commands.add_parser("evolve", help="run up to four promotions or twelve selection waves")
    evolve.add_argument("--baseline", type=Path, required=True, help="completed baseline in the same project")
    holdout = commands.add_parser("holdout", help="transfer the retained 2B patches after selection")
    for command in (baseline_command, evolve, holdout):
        command.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if args.command == "holdout" and not (run / runner.SELECTION).is_file():
        raise ValueError("Finish development selection before evaluating the test panels")
    run.mkdir(parents=True, exist_ok=True)

    with lock(run / "experiment.lock"), reuse_services(run / "output/serving"):
        bound_to_baseline = (run / runner.CYCLE_INPUT).is_file()
        if args.command == "baseline":
            if bound_to_baseline:
                raise ValueError("Use a separate run directory for the baseline")
            variant = config.BATCHED_VARIANT if args.target_evaluation == "continuous" else config.FIXED_VARIANT
            if args.target_evaluation is None and (run / config.CHOICE).exists():
                variant = read_json(run / config.CHOICE)["name"]
            config.prepare(run, variant)
            experiment = study_from_run(run)
            phase = run_tasks(experiment, lambda: baseline.ready_tasks(experiment), baseline.perform)
        elif args.command == "evolve":
            if (run / GATE).is_file() or ((run / FROZEN).is_file() and not bound_to_baseline):
                raise ValueError("Use a separate run directory for E0–E4")
            source = args.baseline.resolve(strict=True)
            runner.baseline_path(run, source.name)
            if source.parent != run.parent or not (source / GATE).is_file():
                raise ValueError("Expected a completed sibling baseline")
            config.prepare(run, read_json(source / config.CHOICE)["name"])
            experiment = study_from_run(run)
            runner.bind(run, source)
            phase = run_tasks(experiment, lambda: runner.workflow_tasks(experiment), runner.perform)
        else:
            from r3_coding.evaluation.holdout import terminal_evaluation

            terminal_evaluation(study_from_run(run))
            return 0
    return 0 if phase in {"passed", "done"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

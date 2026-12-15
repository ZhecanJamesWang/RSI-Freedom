"""CLI entrypoint for R^3 homomorphic 27B-on-27B weight-space programming."""

import argparse
import json
from pathlib import Path

from r3 import config
from r3.evaluation import baseline, transfer
from r3.evaluation.runner import FROZEN, GATE, study_from_run
from r3.evaluation.tasks import run_tasks
from r3.self_edit import runner
from r3.storage import lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("variants", help="list available R^3 study presets")

    probe_cmd = commands.add_parser("probe", help="calibrate target accuracy and throughput on a small sample")
    probe_cmd.add_argument("--run", type=Path, required=True)
    probe_cmd.add_argument("--variant", default=None, choices=config.available_variants())
    probe_cmd.add_argument("--limit", type=int, default=128)
    probe_cmd.add_argument("--max-tokens", type=int, default=None)
    probe_cmd.add_argument("--thinking-tokens", type=int, default=None)
    probe_cmd.add_argument("--output", type=Path, default=None)

    check_cmd = commands.add_parser("check-determinism", help="compare base and zero-LoRA batch-64 scoring")
    check_cmd.add_argument("--run", type=Path, required=True)
    check_cmd.add_argument("--variant", choices=config.available_variants())
    check_cmd.add_argument("--limit", type=int, default=64)
    check_cmd.add_argument("--max-flip-rate", type=float, default=0.02)
    check_cmd.add_argument("--output", type=Path)

    base_cmd = commands.add_parser("baseline", help="evaluate the fixed batch-64 E0 baseline")
    base_cmd.add_argument("--run", type=Path, required=True)
    base_cmd.add_argument("--variant", default=None, choices=config.available_variants())

    evolve_cmd = commands.add_parser("evolve", help="run the paired E0-E4 R^3 evolution cycle")
    evolve_cmd.add_argument("--run", type=Path, required=True)
    evolve_cmd.add_argument("--baseline", type=Path, required=True, help="completed baseline in the same project")
    evolve_cmd.add_argument("--variant", default=None, choices=config.available_variants())

    confirm_cmd = commands.add_parser("confirm", help="evaluate retained editors on disjoint fresh seeds")
    confirm_cmd.add_argument("--run", type=Path, required=True, help="completed or partial evolve run directory")
    confirm_cmd.add_argument("--output", type=Path, required=True)
    confirm_cmd.add_argument("--seeds-per-benchmark", type=int, default=8)
    confirm_cmd.add_argument("--generations", nargs="+", default=None)
    confirm_cmd.add_argument("--seeds", nargs="+", type=int, default=None)

    xfer_cmd = commands.add_parser("transfer", help="evaluate direct solver accuracy of evolved 27B weights")
    xfer_sub = xfer_cmd.add_subparsers(dest="transfer_mode", required=True)
    solver = xfer_sub.add_parser("solver", help="evaluate E0..Ek directly as solvers in Thinking and No-Think modes")
    solver.add_argument("--run", type=Path, required=True, help="completed evolve run directory")
    solver.add_argument("--output", type=Path, required=True)
    solver.add_argument("--thinking-tokens", type=int, default=2048)
    solver.add_argument("--max-tokens", type=int, default=4096)
    solver.add_argument("--generations", nargs="+", default=None)
    solver.add_argument("--benchmarks", nargs="+", default=None)
    solver.add_argument("--limit", type=int, default=200)

    args = parser.parse_args(argv)
    if args.command == "variants":
        for name in config.available_variants():
            print(name)
        return 0
    if args.command == "confirm":
        res = transfer.confirm_evolution(
            args.run, args.output, seeds_per_benchmark=args.seeds_per_benchmark,
            generations=args.generations, seeds=args.seeds,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "transfer":
        res = transfer.transfer_solver(
            args.run, args.output, thinking_tokens=args.thinking_tokens, max_tokens=args.max_tokens,
            generations=args.generations, benchmarks=args.benchmarks, limit=args.limit,
        )
        print(json.dumps(res, indent=2))
        return 0

    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / "experiment.lock"):
        if args.command == "check-determinism":
            from r3.evaluation.determinism import check_determinism

            config.prepare(run, variant=args.variant)
            summary = check_determinism(study_from_run(run), limit=args.limit,
                                        max_flip_rate=args.max_flip_rate, output=args.output)
            print(json.dumps(summary, indent=2))
            return 0 if summary["passed"] else 1
        if args.command == "probe":
            config.prepare(run, variant=args.variant)
            experiment = study_from_run(run)
            res = transfer.run_probe(
                experiment, limit=args.limit, max_tokens=args.max_tokens,
                thinking_tokens=args.thinking_tokens, output=args.output,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.command == "baseline":
            config.prepare(run, variant=args.variant)
            experiment = study_from_run(run)
            if (run / runner.CYCLE_INPUT).is_file():
                raise ValueError("Use a separate run directory for the baseline")
            phase = run_tasks(experiment, lambda: baseline.ready_tasks(experiment), baseline.perform)
            return 0 if phase in {"passed", "done"} else 1
        if args.command == "evolve":
            base_dir = args.baseline.resolve(strict=True)
            variant = args.variant
            if variant is None and (base_dir / config.CHOICE).is_file():
                variant = config.read_json(base_dir / config.CHOICE)["name"]
            config.prepare(run, variant=variant)
            experiment = study_from_run(run)
            bound_to_baseline = (run / runner.CYCLE_INPUT).is_file()
            if (run / GATE).is_file() or ((run / FROZEN).is_file() and not bound_to_baseline):
                raise ValueError("Use a separate run directory for E0-E4")
            runner.bind(run, base_dir, experiment)
            phase = run_tasks(experiment, lambda: runner.workflow_tasks(experiment), runner.perform)
            if phase in {"passed", "done"}:
                return 0
            if phase in {"stalled_attempts", "stalled_waves"}:
                return 2
            return 1
    return 1


if __name__ == "__main__":
    import signal

    # Unwind serving contexts cleanly on SIGTERM so child vLLM processes exit.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())

"""Run one research stage at a time and reuse its completed receipts."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    key: str
    stage: str
    expected: Path
    args: tuple


def task(key, stage, expected, *args):
    return Task(key, stage, expected, args)


def run_tasks(study, ready, perform):
    previous_phase = None
    while True:
        phase, pending = ready()
        if phase != previous_phase:
            print(phase, flush=True)
            previous_phase = phase
        if not pending:
            if phase == "advance":
                continue
            return phase
        for item in pending:
            if (study.run / item.expected).is_file():
                continue
            print(item.key, flush=True)
            perform(study, item)
            if not (study.run / item.expected).is_file():
                raise RuntimeError(f"{item.key} did not publish its receipt")

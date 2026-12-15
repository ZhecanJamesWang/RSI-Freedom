"""Prepare pinned MBPP development and held-out test inputs without model or network access."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from r3_coding.evaluation.grader import grade_case
from r3_coding.storage import read_json


SOURCES = Path(__file__).resolve().parents[1] / "benchmarks"
SHA256 = {
    "development.json": "e2bbbaa12510397e24f3782d7ae93708940c2ce869dae437f2f5193c01140b86",
    "holdout.json": "85146feb579ec3a29a8e6553a552fe3dda682e9a76be7eab404b8df2d1183d7f",
    "grader-controls.json": "bb515d47096e205a645323e36e4fe3a5a398026095449000e770e2ac735ac65d",
}


def _source(folder, name):
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"The pinned source changed: {name}")
    return data


def load_cases(path):
    """Expose only MBPP development rows to the editor and selection loop."""
    payload = read_json(path)
    if (not isinstance(payload, dict) or payload.get("version") != 1
            or set(payload.get("cases", {})) != {"mbpp"}):
        raise ValueError("Expected a version-one MBPP development bank")
    rows = payload["cases"]["mbpp"]
    if (len(rows) != 163 or len({row["id"] for row in rows}) != 163
            or any(row["benchmark"] != "mbpp" or not 511 <= row["task_id"] <= 974
                   or row["id"] != f"mbpp/{row['task_id']}" for row in rows)):
        raise ValueError("Expected 163 distinct MBPP development cases")
    return payload["cases"]


def load_holdout(path):
    panels = read_json(path)
    if ({name: len(rows) for name, rows in panels.items()} != {"mbpp": 257}
            or any(row["benchmark"] != name for name, rows in panels.items() for row in rows)
            or len({row["id"] for rows in panels.values() for row in rows}) != 257):
        raise ValueError("Expected the 257-question MBPP held-out test panel")
    return panels


def diagnostic_reference(case):
    return case["reference"]


def prepare_cases(folder, output):
    """Keep the test panels in a separate file that is read only at transfer time."""
    holdout = output.with_name("holdout.json")
    if output.resolve() == holdout.resolve():
        raise ValueError("Use a separate filename for development cases")
    files = {output: _source(folder, "development.json"), holdout: _source(folder, "holdout.json")}
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing to replace a different case bank: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, content in files.items():
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=output.parent) as directory:
                temp = Path(directory) / path.name
                temp.write_bytes(content)
                temp.replace(path)
    return {"development": len(load_cases(output)["mbpp"]),
            "holdout": {name: len(rows) for name, rows in load_holdout(holdout).items()}}


def check_references(folder):
    """Exercise the isolated grader independently of the editor, target and selection."""
    rows = json.loads(_source(folder, "development.json"))["cases"]["mbpp"]
    for panel in json.loads(_source(folder, "holdout.json")).values():
        rows.extend(panel)
    rows.extend(json.loads(_source(folder, "grader-controls.json")))
    for row in rows:
        passed, error = grade_case(row, row["reference"])
        if not passed:
            raise RuntimeError(f"Reference failed for {row['id']}: {error}")
    return {"reference_passed": len(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="write development and held-out cases separately")
    prepare.add_argument("--output", type=Path, required=True, help="path for the development JSON")
    check = commands.add_parser("check", help="grade the 427 frozen reference programs in isolation on Linux")
    for command in (prepare, check):
        command.add_argument("--sources", type=Path, default=SOURCES, help="defaults to the bundled MBPP sources")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_cases(args.sources, args.output)
    else:
        result = check_references(args.sources)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

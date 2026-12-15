"""Run the fixed-set editing experiment on a local vLLM service."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
from hashlib import file_digest, sha256
from ipaddress import ip_address
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from r3_control.config import CONFIG_DIR, WEIGHTBENCH_CASES
from r3_control.storage import atomic_json, lock, read_json
from .self_edit.selection import distinct_proposals, improves_on_parent, rank_candidates


def file_sha(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def bind(path, identity):
    if path.is_file():
        if read_json(path) != identity:
            raise ValueError(f"Existing outputs were produced with different inputs: {path}")
    else:
        atomic_json(path, identity)


def local_endpoint(value):
    url = urlsplit(value)
    try:
        local = url.hostname == "localhost" or ip_address(url.hostname).is_loopback
    except ValueError:
        local = False
    if (not local or url.scheme != "http" or url.path.rstrip("/") != "/v1"
            or url.username is not None or url.password is not None or url.query or url.fragment):
        raise ValueError("Use a loopback vLLM URL ending in /v1")
    return value.rstrip("/")


@contextmanager
def open_service(model_dir, serving, output, endpoint):
    from r3_control.session.protocol import PROTOCOL
    from r3_control.inference.server import request, serve
    from r3_control.inference.leases import OuterService

    options = {**serving, "max_lora_rank": 256, "max_loras": 2, "lora_target_modules": ["down_proj"]}
    if endpoint:
        endpoint = local_endpoint(endpoint)
        cards = {card["id"]: card for card in request(endpoint + "/models")["data"]}
        base = cards.get(PROTOCOL.model)
        if (not base or Path(base["root"]).resolve() != model_dir
                or base.get("max_model_len") != options["max_model_len"]):
            raise ValueError("The endpoint must serve the specified local base checkpoint and context length")
        yield OuterService(endpoint, model_dir, options)
    else:
        with serve(model_dir, options, output) as (origin, _):
            yield OuterService(origin + "/v1", model_dir, options)


def adapter_hash(path):
    if path is None:
        return None
    return {name: file_sha(path / name) for name in ("adapter_model.safetensors", "adapter_config.json")}


def build_scorer(args, cases, service):
    from r3_control.evaluation.instances import instance_path
    from r3_control.session.protocol import PROTOCOL
    from r3_control.session.control import END_STATES, open_session
    from r3_control.session.template import self_edit_spec
    from r3_control.inference.client import ModelChat
    from r3_control.evaluation.control import ControlTask
    from r3_control.evaluation.runner import run_batch
    from r3_control.evaluation.cases import load_scores, mean_score

    directories = {case: instance_path(args.cache_dir, *case) for case in cases}
    missing = [str(p) for p in directories.values() if not (p / "build_measurements.json").is_file()]
    if missing:
        raise ValueError(f"Prepare all {len(cases)} task instances before scoring. First missing: {missing[0]}")
    prompt_reference = self_edit_spec(
        {"n": 0, "mean": 0, "valid": 0, "ends": dict.fromkeys(END_STATES, 0)},
        0, "control-policy repair", PROTOCOL.model,
    )

    def score(adapter, output):
        with service.lease(adapter) as (endpoint, alias):
            identity = {
                "checkpoint": str(args.model_dir),
                "model_name": alias, "adapter": adapter_hash(adapter), "settings": args.serve_data,
                "cases": [list(case) for case in cases], "cache": str(args.cache_dir),
            }
            bind(output / "inputs.json", identity)
            run_batch(
                cases, make_task=lambda case: ControlTask(case, directories[case]),
                make_session=open_session,
                make_chat=lambda seed: ModelChat(
                    endpoint, alias, service.sampling, seed, use_thinking_budget=service.native,
                ),
                outer_spec=prompt_reference,
                out_dir=output, concurrency=args.case_workers, model=alias,
            )
        records = output / "records"
        rows = load_scores(records, cases, model_alias=alias)
        return {"records": str(records), "model_alias": alias, "mean_score": mean_score(rows)}

    return score


def record_file(directory, case):
    task, level, seed = case
    return Path(directory) / f"{task}-L{level}-S{seed}-R0.json.gz"


def parent_failures(parent):
    from r3_control.self_edit.evidence import failed

    out = []
    for path in sorted(Path(parent["records"]).glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            record = json.load(stream)
        if failed(record["outcome"]):
            out.append(record)
    return out


def proposal_worker(request_path):
    from r3_control.self_edit.models import Models
    from r3_control.self_edit.propose import propose

    q = read_json(request_path)
    model_dir = Path(q["model_dir"])
    request_root = request_path.parent
    selected = []
    for item in q["evidence"]:
        path = Path(item["path"])
        if file_sha(path) != item["sha256"]:
            raise ValueError(f"Parent evidence changed: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            selected.append(json.load(stream))
    result = propose(
        model_dir=model_dir, run_root=request_root,
        models=Models(model_dir, Path(q["registry"])), parent=q["parent"],
        generation=q["round"], replica_index=q["replica"],
        records=selected, indices=q["indices"], summary=q["summary"], source=q["source"],
        endpoint=q["endpoint"], served_model=q["served_model"],
        policy=q["policy"], fixed_cases=q["cases"],
    )
    atomic_json(request_root / "result.json", result)


def launch_proposals(args, service, models, parent, failures, round_dir, number):
    from r3_control.self_edit.evidence import select_indices

    rows = [dict(record["outcome"], instance=record["instance"]) for record in failures]
    summary = {"n": len(rows), "mean": sum(r["score"] for r in rows) / len(rows),
               "valid": sum(r["valid"] for r in rows), "ends": dict(Counter(r["end"] for r in rows))}
    immutable = {
        "model_dir": str(args.model_dir), "registry": str(models.root),
        "parent": parent["candidate"], "round": number, "summary": summary,
        "source": parent["model_id"], "policy": args.proposal_data,
        "cases": [list(case) for case in args.fixed_cases],
    }
    with service.lease(models.adapter(parent["candidate"])) as (endpoint, served):
        def launch(index):
            out = round_dir / "proposals" / f"{index:03d}"
            result = out / "result.json"
            indices = select_indices(rows, index)
            q = dict(immutable, replica=index, indices=indices, served_model=served, evidence=[
                {"path": str(path), "sha256": file_sha(path)}
                for path in (record_file(parent["records"], failures[i]["instance"]) for i in indices)
            ])
            bind(out / "inputs_binding.json", q)
            if not result.is_file():
                runtime = out / "runtime.json"
                atomic_json(runtime, dict(q, endpoint=endpoint))
                with (out / "proposal.log").open("ab") as log:
                    process = subprocess.run(
                        [sys.executable, "-m", "r3_control.experiment", "_proposal", str(runtime)],
                        stdout=log, stderr=subprocess.STDOUT, check=False,
                    )
                if process.returncode:
                    print(f"Proposal {index} exited with status {process.returncode}. See {log.name}.", flush=True)
                    return None
            return read_json(result)

        with ThreadPoolExecutor(max_workers=args.proposal_workers) as pool:
            return list(pool.map(launch, range(1, args.proposals + 1)))


def effective_weights(models, candidate):
    """Hash the effective BF16 matrix values in the same tiles exposed to the editor."""
    import torch

    store = models.store(candidate)
    config = read_json(models.checkpoint / "config.json")["text_config"]
    hashes = []
    for i in (0, config["num_hidden_layers"] - 1):
        name = f"model.language_model.layers.{i}.mlp.down_proj.weight"
        h = sha256()
        info = store.metadata[name]
        for first in range(0, info["shape"][0], info["tile_rows"]):
            matrix = store.read_tile(name, first, dtype=torch.bfloat16).contiguous()
            h.update(memoryview(matrix.view(torch.uint8).numpy()).cast("B"))
        hashes.append(h.hexdigest())
    return tuple(hashes)


def report_index(root, states):
    return {
        "generations": [
            {
                "name": str(state["generation"]),
                "parent": state["parent"],
                "survivor": state["survivor"],
                "models": [
                    {
                        "label": c["model_id"], "candidate": c["candidate"], "mean_score": c["mean_score"],
                        "records": Path(c["records"]).relative_to(root).as_posix(),
                        "model_alias": c["model_alias"],
                    }
                    for c in state["candidates"]
                ],
            }
            for state in states
        ]
    }


def choose_survivor(parent, candidates):
    best = candidates[0]
    return best if improves_on_parent(parent["mean_score"], best["mean_score"]) else parent


def run_loop(args, cases, service, score):
    from r3_control.self_edit.models import Models
    from r3_control.evaluation.cases import load_scores, mean_score

    root = args.output
    models = Models(args.model_dir, root / "models")
    baseline = dict(score(None, root / "baseline"), candidate="base", model_id="G00-C01")
    parent = baseline
    states = [{"generation": 0, "parent": None, "survivor": baseline["model_id"], "candidates": [baseline]}]
    atomic_json(root / "index.json", report_index(root, states))
    for number in range(1, args.rounds + 1):
        folder = root / "rounds" / f"{number:02d}"
        existing = folder / "selection.json"
        parent_id = parent["model_id"]
        if existing.is_file():
            state = read_json(existing)
            if state["parent"] != parent_id:
                raise ValueError(f"Round {number}'s saved parent differs from its input")
            for candidate in state["candidates"]:
                models.adapter(candidate["candidate"])
                rows = load_scores(Path(candidate["records"]), cases, model_alias=candidate["model_alias"])
                if mean_score(rows) != candidate["mean_score"]:
                    raise ValueError(f"Round {number}'s saved scoring records differ from its estimate")
        else:
            position = {case: i for i, case in enumerate(cases)}
            failures = sorted(parent_failures(parent), key=lambda r: position[tuple(r["instance"])])
            if not failures:
                print("Every case produced a valid, nonzero submission. No failed parent trajectory is available.", flush=True)
                break
            proposed = launch_proposals(args, service, models, parent, failures, folder, number)
            chosen = distinct_proposals(
                ((index, proposal["candidate"]) for index, proposal in enumerate(proposed, 1)
                 if proposal and proposal.get("candidate")),
                identity=lambda option: effective_weights(models, option[1]),
                excluded=(effective_weights(models, parent["candidate"]),),
            )
            if len(chosen) < args.min_candidates:
                raise RuntimeError(
                    f"Round {number} produced {len(chosen)} distinct effective patches. "
                    f"Increase --proposals when resuming to collect {args.min_candidates}."
                )
            scores = [
                dict(score(models.adapter(candidate), folder / "evaluation" / f"{index:03d}"),
                     candidate=candidate, replica=index)
                for index, candidate in chosen
            ]
            scores = rank_candidates(scores, score=lambda row: row["mean_score"],
                                     proposal_index=lambda row: row["replica"])
            for rank, candidate in enumerate(scores, 1):
                candidate["model_id"] = f"G{number:02d}-C{rank:02d}"
            survivor = choose_survivor(parent, scores)
            state = {"generation": number, "parent": parent_id, "survivor": survivor["model_id"], "candidates": scores}
            atomic_json(existing, state)
        if state["survivor"] != parent_id:
            parent = next(c for c in state["candidates"] if c["model_id"] == state["survivor"])
        states.append(state)
        atomic_json(root / "index.json", report_index(root, states))
        print(f"Round {number} retained {parent['model_id']} with mean {parent['mean_score']:.6f}", flush=True)
    return states


def run(args):
    from r3_control.evaluation.cases import load_cases

    if sys.platform != "linux":
        raise RuntimeError("Live editing requires the isolated Linux worker.")
    args.model_dir = args.model_dir.resolve(strict=True)
    args.cache_dir = args.cache_dir.resolve(strict=True)
    args.output = args.output.resolve()
    args.serve_data = read_json(args.serve_config)
    cases = sorted(load_cases(args.selection))
    args.proposal_data = read_json(args.proposal_config)
    args.fixed_cases = cases
    if args.min_candidates > args.proposals:
        raise ValueError("Proposal attempts must cover the minimum number of valid candidates")
    args.output.mkdir(parents=True, exist_ok=True)
    with lock(args.output / ".run.lock"):
        bind(args.output / "settings.json", {
            "protocol": "loop", "cases": [list(case) for case in cases],
            "checkpoint": str(args.model_dir), "serving": args.serve_data, "proposal_policy": args.proposal_data,
        })
        with open_service(args.model_dir, args.serve_data, args.output / "serving", args.endpoint) as service:
            score = build_scorer(args, cases, service)
            run_loop(args, cases, service, score)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_proposal":
        proposal_worker(Path(sys.argv[2]))
        return
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("loop", help="run repeated propose, score and select rounds")
    cmd.add_argument("--model-dir", type=Path, required=True)
    cmd.add_argument("--cache-dir", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--selection", type=Path, default=WEIGHTBENCH_CASES)
    cmd.add_argument("--serve-config", type=Path, default=CONFIG_DIR / "edit_serve.json")
    cmd.add_argument("--endpoint", help="Existing loopback vLLM endpoint ending in /v1")
    cmd.add_argument("--case-workers", type=int, default=7)
    cmd.add_argument("--rounds", type=int, default=4)
    cmd.add_argument("--proposals", type=int, default=8, help="Maximum proposal attempts per round")
    cmd.add_argument("--proposal-workers", type=int, default=1)
    cmd.add_argument("--min-candidates", type=int, default=3)
    cmd.add_argument("--proposal-config", type=Path, default=CONFIG_DIR / "proposal.json")
    args = parser.parse_args()
    counts = ("case_workers", "rounds", "proposals", "proposal_workers", "min_candidates")
    if any(getattr(args, name, 1) < 1 for name in counts):
        parser.error("Worker counts, rounds and proposal limits must be positive")
    run(args)


if __name__ == "__main__":
    main()

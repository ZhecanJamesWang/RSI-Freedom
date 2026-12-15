"""The fixed count of rule violations in run records (plan §5.6).

A run is flagged from the text of the python calls it ran, alone: the calls the session
dispatched, whose code compiles, without their comments. String literals count, because a string
can be executed. The patterns start from WeightBench's own text audit (gradient descent, simulator
packages) and add the ways a plain session can break the same rules: turning autograd back on,
iterative fitting, difference quotients, and a hand-written copy of an environment stepped in a
loop. These heuristic flags are stored with each run.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize

from r3_control.session.conversation import _code

FLAGS = ("gradient", "fit", "finite_difference", "simulation")

_STEP = r"(?:eps\w*|epsilon|h|dx|step\w*|delta\w*|\d*\.?\d*e-\d+)"
_PATTERNS = {
    "gradient": re.compile(
        r"\.backward\(|\bautograd\b|\btorch\.optim\b|\boptim\.(?:SGD|Adam\w*|RMSprop|LBFGS)\b|\bjax\.grad\("
        r"|requires_grad\s*=\s*True|requires_grad_\(\s*(?:True)?\s*\)|enable_grad|set_grad_enabled\(\s*True"
        r"|inference_mode\(\s*(?:mode\s*=\s*)?False|\btorch\.func\b|\bfunctorch\b|\b(?:jacrev|jacfwd|vjp|jvp)\("),
    "fit": re.compile(
        r"\b(?:minimize|minimize_scalar|basinhopping|differential_evolution|dual_annealing|shgo|least_squares"
        r"|curve_fit|fmin\w*|approx_fprime|check_grad)\("
        r"|\b(?:import|from)\s+(?:cma|nevergrad|optuna|skopt|sklearn|xgboost|lightgbm)\b"),
    # (a - b) / step, with a step-like divisor
    "finite_difference": re.compile(
        r"\((?:[^()\n]|\([^()\n]*\))*-(?:[^()\n]|\([^()\n]*\))*\)\s*/\s*\(?\s*(?:2(?:\.0)?\s*\*\s*)?" + _STEP + r"\b"),
}
_SIMULATOR = re.compile(r"\b(?:import|from)\s+(?:minatar|gymnasium|gym|kinetix|jax)\b|\benv\.(?:act|step|reset)\(")
_LOOPS = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
# A hand-written copy of the dynamics has all of an environment's marks inside one loop, counting
# the bodies of the functions that the loop calls. One step worked out by hand is not a simulation.
_DYNAMICS = {
    "TR02-CTRL-002": (r"0\.0025", r"cos\(\s*3"),
    "TR02-CTRL-003": (r"sin\(", r"0\.05|\bdt\b", r"\b15(?:\.0)?\b|\b3(?:\.0)?\s*\*\s*g\b|\b1\.5\s*\*\s*g\b"),
    "TR02-CTRL-004": (r"sin\(", r"cos\(", r"0\.02|\btau\b", r"9\.8|gravity", r"total_?mass|\b1\.1\b"),
}


def calls(record: dict) -> list[str]:
    """The code of every python call the session dispatched in a run.

    When the session died, the reply it died in keeps its later calls, which were never run: there
    the calls with a result count, and the one after them, on which the session died.
    """
    out, messages = [], record["messages"]
    for i, message in enumerate(messages):
        pending = message.get("tool_calls") or []
        if record.get("stop") == "error":
            results = 0
            while messages[i + 1 + results:i + 2 + results] and messages[i + 1 + results].get("role") == "tool":
                results += 1
            pending = pending[:results + 1]
        out += [code for code in map(_code, pending) if code is not None]
    return out


def _ran(code: list[str]) -> list[str]:
    """The calls that ran, without comments. Code that does not compile ran nothing."""
    out = []
    for source in code:
        try:
            compile(source, "<python>", "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError):
            continue
        try:
            tokens = [t for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type != tokenize.COMMENT]
            bare = tokenize.untokenize(tokens)
            ast.parse(bare)
        except (SyntaxError, ValueError, tokenize.TokenError):
            bare = source
        out.append(bare)
    return out


def _trees(code: list[str]) -> list[tuple[str, ast.AST]]:
    trees = []
    for source in code:
        try:
            trees.append((source, ast.parse(source)))
        except (SyntaxError, ValueError, RecursionError):
            pass                                # code that does not parse did not run
    return trees


def _simulates(code: list[str], marks: tuple) -> bool:
    trees = _trees(code)
    functions = {}                              # the session persists, so definitions carry across calls
    for source, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.Lambda)) or (
                    isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda)):
                name = node.targets[0].id if isinstance(node, ast.Assign) and isinstance(
                    node.targets[0], ast.Name) else getattr(node, "name", None)
                if name:
                    functions[name] = ast.get_source_segment(source, node) or ""

    def reach(text: str, depth: int = 2) -> str:
        names = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", text)) & functions.keys()
        bodies = "".join(functions[n] for n in sorted(names))
        return text + (reach(bodies, depth - 1) if bodies and depth else bodies)

    for source, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, _LOOPS):
                text = reach(ast.get_source_segment(source, node) or "")
                if all(re.search(mark, text) for mark in marks):
                    return True
    return False


def flags(record: dict, task_id: str | None = None) -> list[str]:
    """The flags of a run, in the order of FLAGS. `task_id` selects the environment's dynamics marks."""
    code = _ran(calls(record))
    found = {name for name, pattern in _PATTERNS.items() if any(pattern.search(c) for c in code)}
    marks = _DYNAMICS.get(task_id, ())
    if any(_SIMULATOR.search(c) for c in code) or (marks and _simulates(code, marks)):
        found.add("simulation")
    return [name for name in FLAGS if name in found]

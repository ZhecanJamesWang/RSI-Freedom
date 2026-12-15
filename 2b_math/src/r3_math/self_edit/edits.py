"""Validate and compose low-rank edits at their served precision.

A self-edit maps parameter names to factor pairs (B, A), meaning W <- W + B @ A, with W of shape
[out, in], B [out, r] and A [r, in]. The model is served in bfloat16, so the edit is its factors
rounded to bfloat16: every function here rounds what it is given, the adapter is written from
`compose` or `served` without further rounding, and norms and ranks are those of the rounded
factors, computed from the factors and never from B @ A.
"""
from __future__ import annotations

import numpy as np

from ..session.protocol import PROTOCOL

# The norm of B @ A is computed to about 1e-13 * ||B||_F * ||A||_F. Factors that cancel so strongly
# that this error could hide an excess over the limit are refused.
VERIFIABLE = 1e6        # largest ||B||_F * ||A||_F accepted, in units of the limit on ||B @ A||_F


def _array(x) -> np.ndarray:
    """The values as served: rounded to float32, then to bfloat16 with ties to even, as torch does."""
    if hasattr(x, "detach"):                      # a torch tensor
        x = x.detach().cpu().float().numpy()
    with np.errstate(over="ignore"):
        x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    rounded = ((bits + ((bits >> 16) & 1) + 0x7FFF) & 0xFFFF0000).view(np.float32)
    return np.where(np.isfinite(x), rounded, x).astype(np.float64)


def served(edit: dict) -> dict:
    """The factors the adapter holds: float32 arrays whose values are exact in bfloat16."""
    return {name: (_array(B).astype(np.float32), _array(A).astype(np.float32)) for name, (B, A) in edit.items()}


def _triangle(B: np.ndarray, A: np.ndarray) -> np.ndarray:
    """A small matrix with the singular values of B @ A."""
    return np.linalg.qr(B, mode="r") @ np.linalg.qr(A.T, mode="r").T


def factor_norm(B, A) -> float:
    """||B @ A||_F."""
    return float(np.linalg.norm(_triangle(_array(B), _array(A))))


def factor_rank(B, A) -> int:
    """Numerical rank of B @ A, with a float32-level tolerance."""
    B, A = _array(B), _array(A)
    s = np.linalg.svd(_triangle(B, A), compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0
    return int((s > s[0] * max(B.shape[0], A.shape[1]) * np.finfo(np.float32).eps).sum())


def check_self_edit(edit, shapes: dict, ref_norms: dict, *, max_rank: int = PROTOCOL.max_rank,
                    max_rel_norm: float = PROTOCOL.max_rel_norm) -> str | None:
    """Return None if the edit is valid, else the reason `submit` reports.

    shapes: editable name -> (out, in). ref_norms: editable name -> ||W||_F of the current target.
    """
    if not isinstance(edit, dict) or not edit:
        return "the edit must be a non-empty dict of name -> (B, A)"
    for name, pair in edit.items():
        if name not in shapes:
            return f"{name!r} is not an editable matrix"
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return f"{name!r}: expected a pair (B, A)"
        try:
            B, A = _array(pair[0]), _array(pair[1])
        except (TypeError, ValueError):
            return f"{name!r}: B and A must be float tensors"
        out_dim, in_dim = shapes[name]
        if B.ndim != 2 or A.ndim != 2 or B.shape[0] != out_dim or A.shape[1] != in_dim or B.shape[1] != A.shape[0]:
            return (f"{name!r}: expected B [{out_dim}, r] and A [r, {in_dim}], "
                    f"got {list(B.shape)} and {list(A.shape)}")
        if not 1 <= B.shape[1] <= max_rank:
            return f"{name!r}: rank {B.shape[1]} is outside 1..{max_rank}"
        if not (np.isfinite(B).all() and np.isfinite(A).all()):
            return f"{name!r}: non-finite values"
        norm, limit = factor_norm(B, A), max_rel_norm * ref_norms[name]
        if np.linalg.norm(B) * np.linalg.norm(A) > VERIFIABLE * limit:
            return (f"{name!r}: ||B||_F * ||A||_F is more than {VERIFIABLE:g} times the limit on ||B @ A||_F, so "
                    "the norm of the product cannot be verified; use factors that do not cancel")
        if norm > limit * (1 + 1e-6):
            return (f"{name!r}: ||B @ A||_F = {norm:.6g} with the factors rounded to bfloat16, which exceeds "
                    f"{max_rel_norm:g} * ||W||_F = {limit:.6g}")
    return None


def describe(edit: dict, ref_norms: dict) -> dict:
    """Per matrix: factor columns, numerical rank and norm relative to W. Logged for every edit."""
    return {name: {"columns": int(_array(B).shape[1]), "rank": factor_rank(B, A),
                   "rel_norm": factor_norm(B, A) / ref_norms[name]}
            for name, (B, A) in sorted(edit.items())}


def compose(edits: list[dict]) -> dict:
    """Concatenate accepted edits into one adapter: the sum of their B @ A per matrix."""
    out: dict = {}
    for edit in edits:
        for name, (B, A) in edit.items():
            B, A = _array(B), _array(A)
            if name in out:
                out[name] = (np.hstack([out[name][0], B]), np.vstack([out[name][1], A]))
            else:
                out[name] = (B, A)
    return out

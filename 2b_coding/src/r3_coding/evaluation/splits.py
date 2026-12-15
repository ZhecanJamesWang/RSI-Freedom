"""Deterministic R³ case partitions and per-session scores."""

import hashlib
import json
from math import isfinite
from statistics import fmean


DEFAULT_PROFILE = {"diag_wrong": 16, "diag_right": 8, "fail": "all_remaining_wrong",
                   "nom": "all_remaining_right", "anchors": 0}


def _ranked(rows, dataset, model):
    seen = set()
    ranked = []
    for row in rows:
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen or type(row.get("correct")) is not bool:
            raise ValueError(f"Invalid or duplicate base result in {dataset}: {case_id!r}")
        seen.add(case_id)
        key = json.dumps([dataset, model, case_id], ensure_ascii=False, separators=(",", ":"))
        ranked.append((bool(row.get("supplement", False)), hashlib.sha256(key.encode("utf-8")).digest(), case_id, row))
    return [row for _, _, _, row in sorted(ranked)]


def build_splits(rows, *, dataset, model, profile=DEFAULT_PROFILE):
    """Reserve 16 failures and 8 successes for diagnosis and score every other MBPP development case."""
    if dataset != "mbpp" or model != "qwen35-2b" or profile != DEFAULT_PROFILE:
        raise ValueError("Expected the pinned MBPP diagnostic and selection profile")
    ordered = _ranked(rows, dataset, model)
    if len(ordered) != 163:
        raise ValueError("Expected all 163 MBPP development results")
    wrong = [row for row in ordered if not row["correct"]]
    right = [row for row in ordered if row["correct"]]
    n_wrong, n_right = profile["diag_wrong"], profile["diag_right"]
    if len(wrong) <= n_wrong or len(right) <= n_right:
        raise ValueError(f"Insufficient selection cases: wrong={len(wrong)}, right={len(right)}")
    return {"diag": wrong[:n_wrong] + right[:n_right], "fail": wrong[n_wrong:], "nom": right[n_right:]}


def _unit(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def baseline_gate(e0_scores, *, expected_sessions=6, profile=None):
    """Validate the complete coding baseline and summarize its observed scores."""
    if profile not in (None, "lean"):
        raise ValueError(f"Unknown coding baseline profile: {profile}")
    rows = tuple(e0_scores)
    if type(expected_sessions) is not int or expected_sessions < 1 or len(rows) != expected_sessions:
        raise ValueError(f"Expected exactly {expected_sessions} complete E0 scores")
    if any(type(row.get("valid_submission")) is not bool or not _unit(row.get("R"))
           or (not _unit(row.get("Deg")) if row["valid_submission"] else row["R"] != 0) for row in rows):
        raise ValueError("Invalid E0 score or validity receipt")
    valid = [row for row in rows if row["valid_submission"]]
    valid_rate = len(valid) / expected_sessions
    mean_score = fmean(row["R"] for row in rows)
    low_deg_count = sum(row["Deg"] <= 0.10 for row in valid)
    low_deg_fraction = low_deg_count / len(valid) if valid else 0.0
    return {"sessions": len(rows), "valid_submissions": len(valid), "valid_rate": valid_rate, "mean_R": mean_score,
            "low_deg_among_valid": low_deg_fraction, "passed": True}

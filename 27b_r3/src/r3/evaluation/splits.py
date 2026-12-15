"""Deterministic R^3 case partitions and per-session baseline gates."""

import hashlib
import json
from math import isfinite
from statistics import fmean


DEFAULT_PROFILE = {"diag_wrong": 16, "diag_right": 8, "fail": 100, "nom": 80, "anchors": 20}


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


def _take(rows, size, description):
    if len(rows) < size:
        raise ValueError(f"{description} requires {size} cases, only {len(rows)} available")
    return rows[:size]


def build_splits(rows, *, dataset, model, anchors, gsm8k_correct=(), excluded_gsm8k_ids=(), profile=DEFAULT_PROFILE):
    """Keep diagnosis task-native, and use nominated GSM8K leftovers only if available for nominal shortages."""
    if not all(isinstance(name, str) and name for name in (dataset, model)):
        raise ValueError("Expected nonempty dataset and base model IDs")
    if (profile.keys() != DEFAULT_PROFILE.keys() or any(type(n) is not int or n < 0 for n in profile.values())
            or not profile["fail"] or not profile["nom"] + profile["anchors"]):
        raise ValueError("Expected nonnegative split sizes and nonempty hidden fail and nominal groups")

    ordered = _ranked(rows, dataset, model)
    wrong = [row for row in ordered if not row["correct"]]
    right = [row for row in ordered if row["correct"]]
    diag_wrong = _take(wrong, profile["diag_wrong"], "Wrong diagnostic set")
    diag_right = _take(right, profile["diag_right"], "Correct diagnostic set")
    fail = _take(wrong[len(diag_wrong):], profile["fail"], "Hidden fail set")
    nominal = right[len(diag_right):len(diag_right) + profile["nom"]]

    native_ids = {row["id"] for row in ordered}
    anchor_candidates = _ranked(anchors, "anchors", model)
    selected_anchors = _take([row for row in anchor_candidates if row["correct"] and row["id"] not in native_ids],
                             profile["anchors"], "Base-passing, disjoint anchor reservoir")
    missing = profile["nom"] - len(nominal)
    if missing:
        excluded = native_ids | set(excluded_gsm8k_ids) | {row["id"] for row in anchor_candidates}
        leftovers = [row for row in _ranked(gsm8k_correct, "gsm8k", model)
                     if row["correct"] and row["id"] not in excluded]
        nominal += _take(leftovers, missing, "Disjoint GSM8K nominal fillers")

    return {"diag": diag_wrong + diag_right, "fail": fail, "nom": nominal + selected_anchors}


def _unit(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def baseline_gate(e0_scores, *, expected_sessions=12, profile=None):
    """Validate the complete baseline and summarize its observed scores."""
    if profile not in (None, "lean"):
        raise ValueError(f"Unknown baseline profile: {profile}")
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

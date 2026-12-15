"""Select outer-loop children using fixed paired scores."""

from collections import Counter
import hashlib
import json
from math import isfinite
from statistics import fmean

from .selection import distinct_proposals, improves_on_parent, rank_candidates


WAVE_SIZE = 16
CHILDREN = 3
INSTANCES = 2
FIXED_REPEATS = 6
TARGET_PROMOTIONS = 4
SEED_SPACE = 1 << 31


def new_state(parent, *, seed=0, target_promotions=TARGET_PROMOTIONS, fixed_pairs=None, quick=False):
    if (not isinstance(parent, str) or not parent or type(seed) is not int
            or type(target_promotions) is not int or target_promotions < 1):
        raise ValueError("Expected a parent ID, integer seed and positive promotion target")
    state = {"parent": parent, "seed": seed, "target_promotions": target_promotions,
             "generation": 0, "attempt": 1, "wave": 0, "done": False}
    if quick:
        state["quick"] = True
    if fixed_pairs is not None:
        state["fixed_pairs"] = [list(pair) for pair in _pairs(fixed_pairs)]
    return state


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).digest()


def proposal_seeds(state, *, count=WAVE_SIZE):
    """Return the active wave's seed list in one-based proposal order."""
    if state["done"] or type(count) is not int or not 1 <= count <= WAVE_SIZE:
        raise ValueError("Expected an active wave and one to sixteen proposal seeds")
    start = state["wave"] * WAVE_SIZE
    if start + WAVE_SIZE > SEED_SPACE:
        raise ValueError("The proposal seed space is exhausted")
    digest = _digest("proposals", state["seed"])
    offset = int.from_bytes(digest[:8], "big")
    stride = int.from_bytes(digest[8:16], "big") | 1
    # An odd stride permutes the power-of-two space without collisions between waves.
    return [(offset + stride * index) % SEED_SPACE for index in range(start, start + count)]


def _wave_children(state, proposals, wave_size, required_children):
    seeds = proposal_seeds(state, count=wave_size)
    if type(required_children) is not int or not 1 <= required_children <= len(seeds):
        raise ValueError("Expected a valid distinct-child count for the proposal wave")
    positions, eligible, identities = set(), [], {}
    for row in proposals:
        index, ended = row.get("proposal_index"), row.get("ended")
        if (type(index) is not int or not 1 <= index <= len(seeds) or index in positions
                or type(row.get("seed")) is not int or row["seed"] != seeds[index - 1]
                or type(ended) not in (int, float) or not isfinite(ended)
                or type(row.get("eligible")) is not bool):
            raise ValueError("Invalid or duplicate completed proposal receipt for this wave")
        positions.add(index)
        if row["eligible"]:
            candidate, patch = row.get("candidate"), row.get("patch_identity")
            if (not isinstance(candidate, str) or not candidate or candidate == state["parent"]
                    or not isinstance(patch, str) or not patch or identities.setdefault(candidate, patch) != patch):
                raise ValueError("Eligible proposal lacks a consistent child ID and validated BF16 patch identity")
            eligible.append(row)

    in_completion_order = sorted(eligible, key=lambda row: (row["ended"], row["proposal_index"]))
    children = distinct_proposals(in_completion_order, identity=lambda row: row["patch_identity"])
    return children[:required_children], len(positions)


def select_children(state, proposals, *, wave_size=WAVE_SIZE, required_children=CHILDREN):
    """Return distinct eligible children in completion order."""
    children, _ = _wave_children(state, proposals, wave_size, required_children)
    return children


def _pair(instance, seed):
    if not isinstance(instance, str) or not instance or type(seed) is not int:
        raise ValueError("Expected an instance ID and integer seed for every session")
    return instance, seed


def _pairs(pairs):
    keys = tuple(_pair(instance, seed) for instance, seed in pairs)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected nonempty unique (instance, seed) pairs")
    return tuple(sorted(keys))


def _scores(rows, pairs, label):
    scores = {}
    for row in rows:
        key = _pair(row.get("instance"), row.get("seed"))
        score = row.get("R")
        if key in scores:
            raise ValueError(f"Duplicate paired session for {label}: {key}")
        if type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Expected an R score in [0, 1] for {label}: {key}")
        scores[key] = score
    missing, unexpected = set(pairs) - scores.keys(), scores.keys() - set(pairs)
    if missing or unexpected:
        raise ValueError(f"{label} has {len(missing)} missing and {len(unexpected)} unexpected paired sessions")
    return [scores[key] for key in pairs]


def _gains(reference, candidate):
    return [right - left for left, right in zip(reference, candidate, strict=True)]


def _fixed_keys(state, fixed_pairs, instances, repeats):
    keys = _pairs(fixed_pairs)
    if "fixed_pairs" in state and keys != _pairs(state["fixed_pairs"]):
        raise ValueError("Fixed paired sessions changed between waves")
    counts = Counter(instance for instance, _ in keys)
    if (type(instances) is not int or instances < 1 or type(repeats) is not int or repeats < 1
            or len(counts) != instances or set(counts.values()) != {repeats}):
        raise ValueError(f"Expected {instances} instances with {repeats} fixed paired seeds each")
    return keys, counts


def select_candidate(state, proposals, parent_rows, paired_rows, fixed_pairs, *, wave_size=WAVE_SIZE,
                     required_children=CHILDREN, instances=INSTANCES, repeats=FIXED_REPEATS, exhausted_proposals=0):
    """Score the admitted children and select a strict best child."""
    children, finished = _wave_children(state, proposals, wave_size, required_children)
    election = {"parent": state["parent"], "wave": state["wave"], "winner": None,
                "children": [row["candidate"] for row in children], "fixed_gain": None}
    if len(children) < required_children:
        if finished + exhausted_proposals != wave_size:
            raise ValueError("The wave still has uncompleted proposals and fewer than the required distinct children")
        return {**election, "reason": "insufficient_children"}

    keys, _ = _fixed_keys(state, fixed_pairs, instances, repeats)
    if set(paired_rows) != set(election["children"]):
        raise ValueError("Expected fixed scores for exactly the selected distinct children")
    parent = _scores(parent_rows, keys, "parent")
    fixed = {}
    for child in children:
        candidate = child["candidate"]
        scores = _scores(paired_rows[candidate], keys, candidate)
        fixed[candidate] = {"mean_score": fmean(scores), "mean_gain": fmean(_gains(parent, scores)),
                            "proposal_index": child["proposal_index"]}
    best = rank_candidates(fixed, score=lambda candidate: fixed[candidate]["mean_score"],
                           proposal_index=lambda candidate: fixed[candidate]["proposal_index"])[0]
    gain = fixed[best]["mean_gain"]
    parent_mean = fmean(parent)
    election.update(best_candidate=best, fixed_gain=gain, parent_mean=parent_mean, fixed_scores=fixed,
                    fixed_pairs=[list(pair) for pair in keys])
    if not improves_on_parent(parent_mean, fixed[best]["mean_score"], paired_gain=gain):
        return {**election, "reason": "fixed_hold"}
    return {**election, "winner": best, "reason": "fixed_promote"}


def close_attempt(state, selection):
    """Close the wave and advance the generation after a strict win."""
    outcome = selection["reason"]
    if (state["done"] or (state["parent"], state["wave"]) != (selection["parent"], selection["wave"])
            or outcome not in {"insufficient_children", "fixed_hold", "fixed_promote"}):
        raise ValueError("The election does not belong to the active parent and wave")
    winner = selection["winner"]
    if outcome == "fixed_promote":
        if winner not in selection["children"] or winner != selection["best_candidate"] or selection["fixed_gain"] <= 0:
            raise ValueError("Expected a strict fixed winner before promotion")
        reason = "promoted"
    else:
        if winner:
            raise ValueError("A held election cannot have a winner")
        reason = outcome

    promoted = reason == "promoted"
    generation = state["generation"] + int(promoted)
    updated = {**state, "parent": winner if promoted else state["parent"], "generation": generation,
            "attempt": 1 if promoted else state["attempt"] + 1, "wave": state["wave"] + 1,
            "done": generation >= state["target_promotions"],
            "last_election": {"reason": reason, "winner": winner, "fixed_gain": selection["fixed_gain"]}}
    if "fixed_pairs" in selection:
        keys = _pairs(selection["fixed_pairs"])
        if "fixed_pairs" in state and keys != _pairs(state["fixed_pairs"]):
            raise ValueError("Fixed paired sessions changed between waves")
        updated["fixed_pairs"] = [list(pair) for pair in keys]
    return updated

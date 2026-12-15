"""WeightBench v3 scoring and paired bootstrap intervals for R^3."""

from collections.abc import Mapping
from math import exp, isclose, isfinite, log
from random import Random
from statistics import fmean


WEIGHTBENCH_PROFILE = "weightbench_v3"
TRIAL_LIMIT = 15
DEFAULT_NORM_LIMIT = 0.10


def _weightbench_score(recovery, degradation, rank, rank_cap, trials):
    if type(rank) is not int or not 1 <= rank <= rank_cap:
        raise ValueError("Expected a declared LoRA rank within the model rank cap")
    if recovery <= degradation:
        return 0.0
    return (recovery * exp(log(0.8) / 0.1 * degradation)
            * (1 - 0.1 * rank / rank_cap) * (1 - 0.1 * trials / TRIAL_LIMIT))


def _outcomes(outcomes, description):
    result = tuple(outcomes)
    if not result or any(type(passed) is not bool for passed in result):
        raise ValueError(f"Expected nonempty Boolean outcomes for {description}")
    return result


def _check_norm_limit(norm_limit, *norms):
    if type(norm_limit) not in (int, float) or not isfinite(norm_limit) or norm_limit <= 0:
        raise ValueError("Expected a positive finite Frobenius norm limit")
    if any(type(norm) not in (int, float) or not isfinite(norm) or not 0 <= norm <= norm_limit + 1e-6
           for norm in norms):
        raise ValueError(f"Relative norm exceeds the Frobenius norm limit or is invalid: {norm_limit}")


def score_repair(hidden_fail, hidden_nom, relative_norms, trials, *, submitted_patch, rank, rank_cap,
                 norm_limit=DEFAULT_NORM_LIMIT):
    if type(submitted_patch) is not bool or type(trials) is not int or not 0 <= trials <= TRIAL_LIMIT:
        raise ValueError("Expected Boolean patch submission and a trial count within the limit")
    reward, recovery, degradation, mean_rho, max_rho = 0.0, None, None, None, None
    qualified = False
    if submitted_patch:
        recovery = fmean(_outcomes(hidden_fail, "hidden fail"))
        nominal = _outcomes(hidden_nom, "hidden nominal")
        degradation = sum(not passed for passed in nominal) / len(nominal)
        norms = tuple(relative_norms.values() if isinstance(relative_norms, Mapping) else relative_norms)
        if not norms or any(type(norm) not in (int, float) or not isfinite(norm) or norm < 0 for norm in norms):
            raise ValueError("Expected a finite nonnegative relative norm for each updated layer")
        mean_rho, max_rho = fmean(norms), max(norms)
        _check_norm_limit(norm_limit, mean_rho, max_rho)
        reward = _weightbench_score(recovery, degradation, rank, rank_cap, trials)
        qualified = recovery > degradation
    elif rank is not None:
        raise ValueError("Expected a null LoRA rank for a session without a patch")
    score = {"R": reward, "Rec": recovery, "Deg": degradation, "mean_rho": mean_rho,
            "n_trials": trials, "valid_submission": qualified, "submitted_patch": submitted_patch,
            "scoring_profile": WEIGHTBENCH_PROFILE, "max_lora_rank": rank}
    if max_rho is not None:
        score["max_rho"] = max_rho
    return score


def validate_repair_score(row, rank_cap, *, norm_limit=DEFAULT_NORM_LIMIT):
    submitted_patch = row.get("submitted_patch")
    trials = row.get("n_trials")
    if (row.get("scoring_profile") != WEIGHTBENCH_PROFILE or type(submitted_patch) is not bool
            or "max_lora_rank" not in row or type(trials) is not int or not 0 <= trials <= TRIAL_LIMIT):
        raise ValueError("Invalid scoring profile or submission metadata")
    rank = row["max_lora_rank"]
    recovery, degradation, mean_rho = row["Rec"], row["Deg"], row["mean_rho"]
    if submitted_patch:
        if not all(type(value) in (int, float) and 0 <= value <= 1 for value in (recovery, degradation)):
            raise ValueError("Invalid hidden outcomes in score receipt")
        _check_norm_limit(norm_limit, mean_rho, row.get("max_rho", mean_rho))
        expected = _weightbench_score(recovery, degradation, rank, rank_cap, trials)
        qualified = recovery > degradation
    else:
        if any(value is not None for value in (rank, recovery, degradation, mean_rho, row.get("max_rho"))):
            raise ValueError("Unexpected patch metrics in score receipt without a submission")
        expected, qualified = 0.0, False
    reward = row.get("R")
    if (row.get("valid_submission") is not qualified or type(reward) not in (int, float)
            or not isclose(reward, expected, rel_tol=1e-12)):
        raise ValueError("Score receipt disagrees with WeightBench v3 or the Rec > Deg gate")


def _paired_gain_stdlib(candidate, reference, seed, draws):
    cand, ref = tuple(candidate), tuple(reference)
    if not cand or len(cand) != len(ref) or draws < 1:
        raise ValueError("Expected equal-length nonempty score vectors and a positive draw count")
    diffs = [left - right for left, right in zip(cand, ref, strict=True)]
    rng = Random(seed)
    samples = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))

    def percentile(p):
        index = p * (draws - 1)
        lower = int(index)
        fraction = index - lower
        return samples[lower] + fraction * (samples[min(lower + 1, draws - 1)] - samples[lower])

    return {
        "n": len(diffs),
        "reference_mean": fmean(ref),
        "candidate_mean": fmean(cand),
        "mean_gain": fmean(diffs),
        "ci95_lower": percentile(0.025),
        "ci95_upper": percentile(0.975),
        "wins": sum(diff > 0 for diff in diffs),
        "ties": sum(diff == 0 for diff in diffs),
        "losses": sum(diff < 0 for diff in diffs),
        "draws": draws,
        "seed": seed,
    }


def paired_gain(candidate, reference, *, seed=20261209, draws=10000, standard_library=False):
    """Compute paired mean gain and 95% bootstrap percentile CI."""
    if standard_library:
        return _paired_gain_stdlib(candidate, reference, seed, draws)
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        return _paired_gain_stdlib(candidate, reference, seed, draws)

    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if cand.ndim != 1 or ref.ndim != 1 or len(cand) != len(ref) or len(cand) == 0:
        raise ValueError("Expected equal-length nonempty 1D score vectors")
    diffs = cand - ref
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(draws, len(diffs)))
    samples = diffs[indices].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "n": int(len(diffs)),
        "reference_mean": float(ref.mean()),
        "candidate_mean": float(cand.mean()),
        "mean_gain": float(diffs.mean()),
        "ci95_lower": float(lo),
        "ci95_upper": float(hi),
        "wins": int((diffs > 0).sum()),
        "ties": int((diffs == 0).sum()),
        "losses": int((diffs < 0).sum()),
        "draws": int(draws),
        "seed": int(seed),
    }

"""WeightBench v3 scoring for the development pool."""

from collections.abc import Mapping
from math import exp, isclose, isfinite, log
from statistics import fmean


WEIGHTBENCH_PROFILE = "weightbench_v3"
TRIAL_LIMIT = 15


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


def score_repair(hidden_fail, hidden_nom, relative_norms, trials, *, submitted_patch, rank, rank_cap):
    if type(submitted_patch) is not bool or type(trials) is not int or not 0 <= trials <= TRIAL_LIMIT:
        raise ValueError("Expected Boolean patch submission and a trial count within the limit")
    reward, recovery, degradation, mean_rho = 0.0, None, None, None
    qualified = False
    if submitted_patch:
        recovery = fmean(_outcomes(hidden_fail, "hidden fail"))
        nominal = _outcomes(hidden_nom, "hidden nominal")
        degradation = sum(not passed for passed in nominal) / len(nominal)
        norms = tuple(relative_norms.values() if isinstance(relative_norms, Mapping) else relative_norms)
        if not norms or any(type(norm) not in (int, float) or not isfinite(norm) or norm < 0 for norm in norms):
            raise ValueError("Expected a finite nonnegative relative norm for each updated layer")
        mean_rho = fmean(norms)
        reward = _weightbench_score(recovery, degradation, rank, rank_cap, trials)
        qualified = recovery > degradation
    elif rank is not None:
        raise ValueError("Expected a null LoRA rank for a session without a patch")
    return {"R": reward, "Rec": recovery, "Deg": degradation, "mean_rho": mean_rho,
            "n_trials": trials, "valid_submission": qualified, "submitted_patch": submitted_patch,
            "scoring_profile": WEIGHTBENCH_PROFILE, "max_lora_rank": rank}


def validate_repair_score(row, rank_cap):
    submitted_patch = row.get("submitted_patch")
    trials = row.get("n_trials")
    if (row.get("scoring_profile") != WEIGHTBENCH_PROFILE or type(submitted_patch) is not bool
            or "max_lora_rank" not in row or type(trials) is not int or not 0 <= trials <= TRIAL_LIMIT):
        raise ValueError("Invalid scoring profile or submission metadata")
    rank = row["max_lora_rank"]
    recovery, degradation, mean_rho = row["Rec"], row["Deg"], row["mean_rho"]
    if submitted_patch:
        if (not all(type(value) in (int, float) and 0 <= value <= 1 for value in (recovery, degradation))
                or type(mean_rho) not in (int, float) or not isfinite(mean_rho) or mean_rho < 0):
            raise ValueError("Invalid hidden outcomes in score receipt")
        expected = _weightbench_score(recovery, degradation, rank, rank_cap, trials)
        qualified = recovery > degradation
    else:
        if any(value is not None for value in (rank, recovery, degradation, mean_rho)):
            raise ValueError("Unexpected patch metrics in score receipt without a submission")
        expected, qualified = 0.0, False
    reward = row.get("R")
    if (row.get("valid_submission") is not qualified or type(reward) not in (int, float)
            or not isclose(reward, expected, rel_tol=1e-12)):
        raise ValueError("Score receipt disagrees with WeightBench v3 or the Rec > Deg gate")

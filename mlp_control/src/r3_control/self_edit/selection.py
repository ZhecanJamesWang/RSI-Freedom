"""Admit distinct weight edits and compare scored candidates with their parent."""


def distinct_proposals(proposals, *, identity, excluded=()):
    """Keep the first proposal for each effective edit in the given proposal order."""
    seen = set(excluded)
    candidates = []
    for proposal in proposals:
        signature = identity(proposal)
        if signature not in seen:
            seen.add(signature)
            candidates.append(proposal)
    return candidates


def rank_candidates(candidates, *, score, proposal_index):
    """Rank by descending score and break candidate ties by proposal index."""
    return sorted(candidates, key=lambda candidate: (-score(candidate), proposal_index(candidate)))


def improves_on_parent(parent_score, candidate_score, *, paired_gain=None):
    """Promote only a strict improvement, including paired gain when required."""
    return candidate_score > parent_score and (paired_gain is None or paired_gain > 0)

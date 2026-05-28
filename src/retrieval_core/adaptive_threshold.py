"""Adaptive score floors for staged semantic retrieval (post-rerank)."""
from __future__ import annotations

import statistics


def adaptive_rerank_floor(
    scores: list[float],
    *,
    absolute_min: float = 0.25,
) -> float:
    """
    Data-driven floor from rerank score distribution.
    Keeps precision high while avoiding empty results when scores cluster low.
    """
    if not scores:
        return absolute_min
    if len(scores) == 1:
        return min(scores[0], max(absolute_min, scores[0] * 0.85))

    top = max(scores)
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    # Small candidate pools: do not over-tighten (was emptying lender+product queries)
    if n <= 12:
        return max(absolute_min, top - 0.18)
    p75_idx = min(n - 1, int(0.75 * (n - 1)))
    p75 = sorted_scores[p75_idx]
    adaptive = max(absolute_min, min(p75, top - 0.12))
    return min(adaptive, top)


def filter_users_by_rerank(
    users: list[dict],
    *,
    absolute_min: float,
    profile: str | None = None,
) -> tuple[list[dict], float]:
    """Drop users below adaptive rerank floor."""
    scores = [
        float(u.get("rerank_score") if u.get("rerank_score") is not None else u.get("final_score") or 0)
        for u in users
    ]
    # Small lender pools: adaptive p75 was emptying valid HDFC+home-loan cohorts
    if profile in ("lender_specific", "lender_product") and len(users) <= 25:
        floor = absolute_min
    else:
        floor = adaptive_rerank_floor(scores, absolute_min=absolute_min)
    kept = [
        u
        for u in users
        if float(
            u.get("rerank_score")
            if u.get("rerank_score") is not None
            else u.get("final_score") or 0
        )
        >= floor
    ]
    return kept, floor


def soft_fallback_users(
    users: list[dict],
    *,
    max_users: int = 10,
) -> list[dict]:
    """Return top-N by rerank/final score when strict filter yields zero."""
    ranked = sorted(
        users,
        key=lambda u: float(u.get("rerank_score") or u.get("final_score") or 0),
        reverse=True,
    )
    return ranked[:max_users]

"""Reciprocal Rank Fusion for BM25 + dense lists."""
from __future__ import annotations

from src.config import RRF_K


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int | None = None,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """
    RRF score(id) = sum_i w_i / (k + rank_i(id))
    ranked_lists: each list is [(id, raw_score)] sorted desc by raw_score.
    """
    k = k or RRF_K
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}

    for w, lst in zip(weights, ranked_lists):
        for rank, (doc_id, _) in enumerate(lst):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused

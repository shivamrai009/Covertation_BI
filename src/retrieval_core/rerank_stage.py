"""Cross-encoder reranking for MODE A fused user candidates."""
from __future__ import annotations

import logging
from typing import Any

from src.config import (
    MIN_SEMANTIC_RERANK_SCORE,
    SEMANTIC_RERANK_CANDIDATES,
    SEMANTIC_SOFT_FALLBACK,
    SEMANTIC_SOFT_FALLBACK_MAX,
    USE_SEMANTIC_RERANK,
)
from src.retrieval_core.adaptive_threshold import (
    filter_users_by_rerank,
    soft_fallback_users,
)
from src.retrieval_core.explain import build_match_explanation
from src.retrieval_core.precision_gate import apply_precision_gates
from src.retrieval_v2.reranker import rerank_pairs, reranker_backend

logger = logging.getLogger(__name__)


def rerank_and_filter_users(
    query: str,
    users: list[dict],
    *,
    decomposition: dict | None = None,
    metadata_filters: dict | None = None,
    absolute_min: float | None = None,
    soft_fallback: bool | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """
    Stage 2–3: cross-encoder rerank → adaptive threshold → optional soft fallback.
    Returns (filtered_users, stage_metadata).
    """
    backend = reranker_backend()
    rerank_available = USE_SEMANTIC_RERANK and backend != "disabled"
    meta: dict[str, Any] = {
        "reranker": backend,
        "rerank_enabled": rerank_available,
    }
    if not users:
        meta["adaptive_floor"] = None
        return [], meta

    absolute_min = absolute_min if absolute_min is not None else MIN_SEMANTIC_RERANK_SCORE
    profile = str((decomposition or {}).get("retrieval_profile") or "broad_semantic")
    if profile in ("lender_specific", "lender_product"):
        from src.config import MIN_SEMANTIC_RERANK_SCORE_LENDER

        absolute_min = min(absolute_min, MIN_SEMANTIC_RERANK_SCORE_LENDER)
    elif profile == "broad_semantic":
        absolute_min = min(absolute_min, 0.32)
    candidates = users[:SEMANTIC_RERANK_CANDIDATES]

    if rerank_available:
        passages = [
            (u["user_id"], (u.get("best_turn_text") or "")[:1500])
            for u in candidates
            if u.get("user_id")
        ]
        reranked = rerank_pairs(query, passages, top_n=len(passages))
        rank_map = {uid: score for uid, score in reranked}
        meta["rerank_scores"] = {uid: round(score, 4) for uid, score in rank_map.items()}
        for u in candidates:
            rs = rank_map.get(u["user_id"])
            if rs is None:
                rs = float(u.get("final_score") or 0) * 0.85
            u["rerank_score"] = round(rs, 4)
            fusion_prior = float(u.get("final_score") or 0)
            u["final_score"] = round(0.35 * fusion_prior + 0.65 * rs, 4)
            u["retrieval_stage"] = "reranked"
        candidates.sort(key=lambda u: float(u.get("final_score") or 0), reverse=True)
    else:
        # Degraded mode: keep fusion score as rerank score.
        meta["degraded_mode"] = True
        for u in candidates:
            u["rerank_score"] = round(float(u.get("final_score") or 0), 4)
            u["retrieval_stage"] = "fusion_only"

    kept, floor = filter_users_by_rerank(
        candidates,
        absolute_min=absolute_min,
        profile=profile,
    )
    meta["adaptive_floor"] = round(floor, 4)
    meta["candidates_in"] = len(candidates)
    meta["after_adaptive"] = len(kept)

    kept, precision_meta = apply_precision_gates(
        kept,
        query=query,
        metadata_filters=metadata_filters,
        decomposition=decomposition,
    )
    meta["precision_gate"] = precision_meta

    use_fallback = SEMANTIC_SOFT_FALLBACK if soft_fallback is None else soft_fallback
    if not kept and use_fallback and candidates:
        kept = soft_fallback_users(candidates, max_users=SEMANTIC_SOFT_FALLBACK_MAX)
        meta["soft_fallback"] = True
        for u in kept:
            u["retrieval_stage"] = "fallback"

    if decomposition is not None:
        for u in kept:
            u["match_explanation"] = build_match_explanation(
                u, query=query, decomposition=decomposition
            )

    return kept, meta

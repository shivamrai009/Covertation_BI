"""Structured retrieval observability for developer / UI debug panels."""
from __future__ import annotations

from typing import Any


def build_retrieval_debug(
    *,
    query: str,
    profile: str,
    fusion_mode: str,
    sub_query_results: list[dict],
    fused_before_rerank: list[dict],
    fused_after: list[dict],
    rerank_meta: dict | None = None,
    search_threshold: float | None = None,
    fusion_floor: float | None = None,
) -> dict[str, Any]:
    """JSON-safe debug payload attached to decomposition."""
    subquery_scores: dict[str, Any] = {}
    dense_scores: dict[str, list[float]] = {}
    bm25_scores: dict[str, list[float]] = {}
    rrf_scores: dict[str, list[float]] = {}

    for sq in sub_query_results:
        sid = str(sq.get("sub_query_id"))
        hits = sq.get("hits") or []
        subquery_scores[sid] = {
            "text": sq.get("sub_query_text"),
            "weight": sq.get("weight"),
            "hits_count": len(hits),
            "top_users": [
                {
                    "user_id": h.get("user_id"),
                    "score": h.get("score"),
                    "rrf_score": h.get("rrf_score"),
                    "retrieval": h.get("retrieval"),
                }
                for h in sorted(hits, key=lambda x: float(x.get("score") or 0), reverse=True)[:8]
            ],
        }
        for h in hits:
            uid = h.get("user_id")
            if not uid:
                continue
            sc = float(h.get("score") or 0)
            dense_scores.setdefault(uid, []).append(sc)
            if h.get("rrf_score") is not None:
                rrf_scores.setdefault(uid, []).append(float(h["rrf_score"]))

    kept_ids = {u.get("user_id") for u in fused_after}
    rejected: list[dict[str, str]] = []
    for u in fused_before_rerank:
        uid = u.get("user_id")
        if uid in kept_ids:
            continue
        rejected.append(
            {
                "user_id": uid,
                "rejection_reason": _rejection_reason(u, rerank_meta),
                "final_score": u.get("final_score"),
                "rerank_score": u.get("rerank_score"),
                "fusion_mode": fusion_mode,
            }
        )

    rerank_scores = (rerank_meta or {}).get("rerank_scores") or {}
    if isinstance(rerank_scores, dict):
        cross_encoder_scores = dict(rerank_scores)
    else:
        cross_encoder_scores = {}

    return {
        "query": query,
        "retrieval_profile": profile,
        "fusion_mode": fusion_mode,
        "search_threshold": search_threshold,
        "fusion_score_floor": fusion_floor,
        "subquery_scores": subquery_scores,
        "dense_scores": {k: v[:5] for k, v in dense_scores.items()},
        "bm25_scores": bm25_scores,
        "rrf_scores": {k: v[:5] for k, v in rrf_scores.items()},
        "cross_encoder_scores": cross_encoder_scores,
        "candidates_before_rerank": len(fused_before_rerank),
        "candidates_after_rerank": len(fused_after),
        "rejection_reasons": rejected[:25],
        "rerank_stage": rerank_meta or {},
    }


def _rejection_reason(user: dict, rerank_meta: dict | None) -> str:
    uid = str(user.get("user_id") or "")
    pg = (rerank_meta or {}).get("precision_gate") or {}
    by_user = pg.get("rejections_by_user") or {}
    if uid and uid in by_user:
        return f"precision_gate:{by_user[uid]}"
    if user.get("retrieval_stage") == "fallback":
        return "soft_fallback"
    rs = user.get("rerank_score")
    if rs is not None and rerank_meta:
        floor = rerank_meta.get("adaptive_floor")
        if floor is not None and float(rs) < float(floor):
            return f"rerank_below_adaptive_floor({floor})"
    if pg.get("rejected"):
        return "precision_gate"
    return "fusion_or_rerank_filter"

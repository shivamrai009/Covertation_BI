"""Build per-user match explainability payloads for API / UI."""
from __future__ import annotations

from typing import Any


def _confidence_label(final_score: float, rerank_score: float | None) -> str:
    score = rerank_score if rerank_score is not None else final_score
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def build_match_explanation(
    user: dict[str, Any],
    *,
    query: str,
    decomposition: dict | None = None,
) -> dict[str, Any]:
    decomposition = decomposition or {}
    intent = decomposition.get("intent") or {}
    matched = user.get("sub_queries_matched") or []
    rerank = user.get("rerank_score")
    final = float(user.get("final_score") or 0)
    retrieval = user.get("retrieval") or "hybrid"
    fusion_mode = decomposition.get("fusion_mode") or user.get("fusion_mode")

    sub_bits = [
        f"sub-query #{m.get('sub_query_id')} (sim {m.get('score')})"
        for m in matched[:4]
    ]
    summary_parts = []
    if intent.get("product"):
        summary_parts.append(f"Intent: {intent['product']}")
    if user.get("lender"):
        summary_parts.append(f"Lender: {user['lender']}")
    if sub_bits:
        summary_parts.append("Matched " + ", ".join(sub_bits))
    if rerank is not None:
        summary_parts.append(f"Rerank {rerank:.2f}")
    summary = " · ".join(summary_parts) if summary_parts else "Semantic similarity match"

    return {
        "intent": intent.get("product"),
        "topics": intent.get("topics") or [],
        "sub_queries_matched": matched,
        "lender_alias": user.get("lender"),
        "confidence": _confidence_label(final, rerank),
        "semantic_score": final,
        "rerank_score": rerank,
        "lexical_contribution": user.get("rrf_score"),
        "retrieval_backend": retrieval,
        "fusion_mode": fusion_mode,
        "stage": user.get("retrieval_stage") or "strict",
        "summary": summary,
    }

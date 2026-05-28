"""Keep only users that are truly relevant — stop filling to TOP_K with weak hits."""
from __future__ import annotations

import re

from src.config import (
    MIN_USER_RELEVANCE_SCORE,
    RELATIVE_SCORE_RATIO,
    TOP_K_CHUNKS,
)
from src.metadata import chunk_user_matches_filter_topics, extract_user_text
from src.plan_types import QueryPlan


def _composite_score(hit) -> float:
    rerank = float(getattr(hit, "rerank_score", 0) or 0)
    score = float(getattr(hit, "score", 0) or 0)
    vector = float(getattr(hit, "vector_score", 0) or 0)
    rrf = float(getattr(hit, "rrf_score", 0) or 0)
    if rerank >= 0.05:
        return 0.5 * rerank + 0.35 * min(score, 1.0) + 0.15 * rrf
    return max(score, 0.7 * vector + 0.3 * score)


def _query_terms(query: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "about", "users", "user", "find", "show",
        "many", "how", "are", "who", "what", "customers", "discussing", "asking",
    }
    words = set(re.findall(r"\w+", query.lower(), flags=re.UNICODE))
    return {w for w in words if len(w) > 2 and w not in stop}


def _term_overlap(query: str, text: str) -> float:
    q = _query_terms(query)
    if not q:
        return 1.0
    t = set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))
    if not t:
        return 0.0
    return len(q & t) / len(q)


def _has_plan_filters(plan: QueryPlan) -> bool:
    f = plan.filters or {}
    return bool(f.get("topics") or f.get("lenders") or (f.get("sentiment_proxy") not in (None, "", "any")))


def _passes_overlap(plan: QueryPlan, query: str, hit, composite: float) -> bool:
    if composite >= 0.55:
        return True
    text = extract_user_text(getattr(hit, "chunk_text", "") or "")
    overlap = _term_overlap(plan.semantic_query or query, text)
    return overlap >= 0.2 or (overlap >= 0.12 and composite >= 0.38)


def apply_relevance_gate(
    hits: list,
    plan: QueryPlan,
    query: str,
    *,
    top_k_max: int | None = None,
) -> list:
    """
    Return only relevant users (variable count), max top_k_max.
    Stops when score falls below absolute min or relative ratio vs top hit.
    """
    if not hits:
        return []

    top_k_max = top_k_max or TOP_K_CHUNKS
    filter_topics = (plan.filters or {}).get("topics")

    scored: list[tuple] = []
    for h in hits:
        if filter_topics and not chunk_user_matches_filter_topics(
            getattr(h, "chunk_text", "") or "", filter_topics, regex_only=True
        ):
            continue
        s = _composite_score(h)
        scored.append((h, s))

    if not scored:
        return []

    scored.sort(key=lambda x: x[1], reverse=True)
    top_score = scored[0][1]
    floor = max(MIN_USER_RELEVANCE_SCORE, top_score * RELATIVE_SCORE_RATIO)

    out: list = []
    prev = top_score
    for h, s in scored:
        if s < floor:
            break
        if prev > 0 and s < prev * 0.82 and len(out) >= 3:
            break
        if not _passes_overlap(plan, query, h, s):
            continue
        flags = getattr(h, "contamination_flags", None) or []
        if "topic_mismatch_user_line" in flags or "assistant_pollution" in flags:
            continue
        out.append(h)
        prev = s
        if len(out) >= top_k_max:
            break

    return out


def apply_cohort_filter(hits: list, plan: QueryPlan, query: str) -> list:
    """SQL cohort mode: keep all ranked users that pass topic user-line guard only."""
    filter_topics = (plan.filters or {}).get("topics")
    if not filter_topics:
        return hits
    out = []
    for h in hits:
        if chunk_user_matches_filter_topics(
            getattr(h, "chunk_text", "") or "", filter_topics, regex_only=True
        ):
            out.append(h)
    return out

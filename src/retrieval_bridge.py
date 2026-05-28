"""Unified retrieve/count — legacy chunks or Hybrid V2."""
from __future__ import annotations

from src.cohort_retrieval import (
    count_matching_users,
    has_sql_cohort,
    retrieve_cohort_v1,
)
from src.config import LIST_USER_LIMIT, TOP_K_CHUNKS, USE_RETRIEVAL_V2
from src.plan_types import QueryPlan
from src.retrieval import RetrievedChunk
from src.retrieval import count_distinct_users as _count_v1_legacy
from src.retrieval import retrieve as _retrieve_v1
from src.retrieval_v2 import RetrievedHit
from src.retrieval_v2.cohort import count_matching_users_v2, retrieve_cohort_v2
from src.relevance_gate import apply_cohort_filter, apply_relevance_gate


def _list_limit(top_k: int | None) -> int:
    if top_k is not None and top_k > 0:
        return top_k
    lim = LIST_USER_LIMIT
    return 10000 if lim <= 0 else lim


def retrieve(
    plan: QueryPlan,
    top_k: int | None = None,
    *,
    query_text: str | None = None,
) -> list[RetrievedChunk] | list[RetrievedHit]:
    """Route to V1/V2; plan.qualifiers and plan.must_cooccur forwarded to engines."""
    q = query_text or plan.semantic_query or ""
    limit = _list_limit(top_k)

    if has_sql_cohort(plan):
        if USE_RETRIEVAL_V2:
            raw = retrieve_cohort_v2(plan, max_users=limit)
        else:
            raw = retrieve_cohort_v1(plan, max_users=limit)
        return apply_cohort_filter(raw, plan, q)

    fetch_k = min(limit, 200)
    if USE_RETRIEVAL_V2:
        from src.retrieval_v2.engine import retrieve_v2

        raw = retrieve_v2(plan, top_k=fetch_k)
    else:
        raw = _retrieve_v1(plan, top_k=fetch_k)
    return apply_relevance_gate(raw, plan, q, top_k_max=min(limit, TOP_K_CHUNKS))


def count_users(plan: QueryPlan) -> int | None:
    """Exact total when SQL filters define a cohort; None for open semantic search."""
    if not has_sql_cohort(plan):
        return None
    if USE_RETRIEVAL_V2:
        try:
            return count_matching_users_v2(plan)
        except Exception:
            pass
    try:
        return count_matching_users(plan)
    except Exception:
        return _count_v1_legacy(plan)

"""Return ALL users matching SQL filters (ranked), not a fixed top-30 cap."""
from __future__ import annotations

from src.config import LIST_USER_LIMIT
from src.metadata import chunk_user_matches_filter_topics, extract_user_text
from src.plan_types import QueryPlan
from src.retrieval import (
    RetrievedChunk,
    _rank_within_candidates,
    _resolve_candidate_ids,
    get_chroma_collection,
)
from src.embeddings import embed_query
import numpy as np


def _has_meaningful_filters(plan: QueryPlan) -> bool:
    """Date-only range must not define a cohort (matches entire corpus)."""
    f = plan.filters or {}
    if f.get("topics") or f.get("lenders"):
        return True
    if f.get("sentiment_proxy") not in (None, "", "any"):
        return True
    return False


def has_sql_cohort(plan: QueryPlan) -> bool:
    if not _has_meaningful_filters(plan):
        return False
    ids, _ = _resolve_candidate_ids(plan)
    return ids is not None and len(ids) > 0


def count_matching_users(plan: QueryPlan) -> int:
    """Distinct users matching plan SQL + user-line topic guard."""
    from src.db import db_session
    from src.sql_builder import build_sql_where

    where, params, _ = build_sql_where(plan, table="chunks")
    filter_topics = (plan.filters or {}).get("topics")
    sql = f"SELECT user_id, chunk_text FROM chunks WHERE {where}"
    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    users: set[str] = set()
    for row in rows:
        if filter_topics and not chunk_user_matches_filter_topics(
            row["chunk_text"], filter_topics, regex_only=True
        ):
            continue
        users.add(row["user_id"])
    return len(users)


def retrieve_cohort_v1(plan: QueryPlan, *, max_users: int | None = None) -> list[RetrievedChunk]:
    max_users = max_users if max_users and max_users > 0 else LIST_USER_LIMIT
    candidate_ids, _ = _resolve_candidate_ids(plan)
    if not candidate_ids:
        return []

    collection = get_chroma_collection()
    query_vec = np.array(embed_query(plan.semantic_query), dtype=np.float32)
    filter_topics = (plan.filters or {}).get("topics")
    filter_lenders = (plan.filters or {}).get("lenders")
    filter_sentiment = (plan.filters or {}).get("sentiment_proxy")

    ranked = _rank_within_candidates(
        collection, query_vec, candidate_ids,
        filter_topics, filter_lenders, filter_sentiment,
    )
    if not ranked:
        return []

    from src.db import db_session
    from src.metadata import metadata_match_bonus

    scored: list[RetrievedChunk] = []
    for chunk_id, fused, vector_score, meta, doc in ranked:
        with db_session() as conn:
            row = conn.execute(
                "SELECT chunk_text, topics, lenders, sentiment_proxy FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        chunk_text = row["chunk_text"] if row else doc
        if filter_topics and not chunk_user_matches_filter_topics(
            chunk_text, filter_topics, regex_only=True
        ):
            continue
        scored.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                user_id=meta.get("user_id", ""),
                conversation_id=meta.get("conversation_id", ""),
                start_ts=meta.get("start_ts", ""),
                chunk_text=chunk_text,
                topics=meta.get("topics", "") or (row["topics"] if row else ""),
                lenders=meta.get("lenders", "") or (row["lenders"] if row else ""),
                sentiment_proxy=meta.get("sentiment_proxy", "neutral"),
                score=fused,
                vector_score=vector_score,
                metadata_score=metadata_match_bonus(
                    meta.get("topics", ""), meta.get("lenders", ""),
                    meta.get("sentiment_proxy", "neutral"),
                    filter_topics, filter_lenders, filter_sentiment,
                ),
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for ch in scored:
        if ch.user_id in seen:
            continue
        seen.add(ch.user_id)
        out.append(ch)
        if len(out) >= max_users:
            break
    return out

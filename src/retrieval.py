"""Hybrid retrieval: metadata filters + vector search + fusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import MAX_CANDIDATE_RANK, METADATA_WEIGHT, TOP_K_CHUNKS, VECTOR_WEIGHT
from src.db import db_session
from src.sql_builder import build_sql_where
from src.embeddings import embed_query
from src.indexing import get_chroma_collection
from src.metadata import chunk_user_matches_filter_topics, metadata_match_bonus
from src.plan_types import QueryPlan

# When SQL pre-filter matches, rank inside that set (not global top-100 then filter).


@dataclass
class RetrievedChunk:
    chunk_id: str
    user_id: str
    conversation_id: str
    start_ts: str
    chunk_text: str
    topics: str
    lenders: str
    sentiment_proxy: str
    score: float
    vector_score: float
    metadata_score: float


def _sqlite_candidates(plan: QueryPlan, *, include_dates: bool = True) -> set[str] | None:
    """Return chunk_ids matching metadata filters, or None if no filters."""
    filters = plan.filters or {}
    topics = filters.get("topics") or []
    lenders = filters.get("lenders") or []
    sentiment = filters.get("sentiment_proxy")
    time_range = plan.time_range or {} if include_dates else {}
    start = time_range.get("start", "")
    end = time_range.get("end", "")

    if not topics and not lenders and not sentiment and not start:
        return None

    clauses = ["1=1"]
    params: list = []

    filter_parts = []
    if topics:
        topic_clauses = []
        for t in topics:
            topic_clauses.append("topics LIKE ?")
            params.append(f"%{t}%")
        filter_parts.append(f"({' OR '.join(topic_clauses)})")

    if lenders:
        lender_clauses = []
        for l in lenders:
            lender_clauses.append("lenders LIKE ?")
            params.append(f"%{l}%")
        filter_parts.append(f"({' OR '.join(lender_clauses)})")

    if filter_parts:
        clauses.append(f"({' OR '.join(filter_parts)})")

    if sentiment and sentiment != "any":
        clauses.append("sentiment_proxy = ?")
        params.append(sentiment)

    if start:
        clauses.append("start_ts >= ?")
        params.append(start)
    if end:
        clauses.append("end_ts <= ?")
        params.append(f"{end} 23:59:59")

    sql = f"SELECT chunk_id FROM chunks WHERE {' AND '.join(clauses)}"

    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {r["chunk_id"] for r in rows}


def _plan_with_relaxed_filters(plan: QueryPlan) -> list[tuple[QueryPlan, str]]:
    """Try progressively looser SQL filters before giving up."""
    attempts: list[tuple[QueryPlan, str]] = [(plan, "strict")]
    current = plan

    if (plan.filters or {}).get("sentiment_proxy"):
        f2 = dict(plan.filters or {})
        f2["sentiment_proxy"] = None
        current = QueryPlan(
            semantic_query=plan.semantic_query,
            filters=f2,
            time_range=dict(plan.time_range or {}),
            top_k=plan.top_k,
            intent=plan.intent,
            planner_backend=plan.planner_backend,
        )
        attempts.append((current, "no_sentiment"))

    if plan.time_range:
        p3 = QueryPlan(
            semantic_query=plan.semantic_query,
            filters=dict(current.filters or {}),
            time_range={},
            top_k=plan.top_k,
            intent=plan.intent,
            planner_backend=plan.planner_backend,
        )
        attempts.append((p3, "no_dates"))

    return attempts


def _resolve_candidate_ids(plan: QueryPlan) -> tuple[set[str] | None, str]:
    for attempt_plan, label in _plan_with_relaxed_filters(plan):
        candidate_ids = _sqlite_candidates(attempt_plan)
        if candidate_ids is None:
            return None, label
        if candidate_ids:
            return candidate_ids, label
    return set(), "empty"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _rank_within_candidates(
    collection,
    query_vec: np.ndarray,
    candidate_ids: set[str],
    filter_topics,
    filter_lenders,
    filter_sentiment,
) -> list[tuple[str, float, float, dict, str]]:
    """Score only SQL-filtered chunks — fixes missing hits when global ANN top-k skips them."""
    ids_list = list(candidate_ids)
    if not ids_list:
        return []

    ranked: list[tuple[str, float, float, dict, str]] = []
    batch = 200
    for i in range(0, len(ids_list), batch):
        batch_ids = ids_list[i : i + batch]
        got = collection.get(
            ids=batch_ids,
            include=["embeddings", "metadatas", "documents"],
        )
        for idx, chunk_id in enumerate(got["ids"] or []):
            emb = got["embeddings"][idx]
            if emb is None:
                continue
            vec = np.array(emb, dtype=np.float32)
            vector_score = _cosine(query_vec, vec)
            meta = (got["metadatas"] or [{}])[idx] or {}
            meta_bonus = metadata_match_bonus(
                meta.get("topics", ""),
                meta.get("lenders", ""),
                meta.get("sentiment_proxy", "neutral"),
                filter_topics,
                filter_lenders,
                filter_sentiment,
            )
            fused = VECTOR_WEIGHT * vector_score + METADATA_WEIGHT * meta_bonus
            doc = (got["documents"] or [""])[idx] or ""
            ranked.append((chunk_id, fused, vector_score, meta, doc))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def _global_chroma_query(
    collection,
    query_embedding: list[float],
    n_results: int,
    candidate_ids: set[str] | None,
    filter_topics,
    filter_lenders,
    filter_sentiment,
) -> list[tuple[str, float, float, dict, str]]:
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    if not results["ids"] or not results["ids"][0]:
        return []

    ranked: list[tuple[str, float, float, dict, str]] = []
    for idx, chunk_id in enumerate(results["ids"][0]):
        if candidate_ids is not None and chunk_id not in candidate_ids:
            continue
        meta = results["metadatas"][0][idx]
        vector_score = 1.0 - results["distances"][0][idx]
        meta_bonus = metadata_match_bonus(
            meta.get("topics", ""),
            meta.get("lenders", ""),
            meta.get("sentiment_proxy", "neutral"),
            filter_topics,
            filter_lenders,
            filter_sentiment,
        )
        fused = VECTOR_WEIGHT * vector_score + METADATA_WEIGHT * meta_bonus
        doc = results["documents"][0][idx]
        ranked.append((chunk_id, fused, vector_score, meta, doc))
    return ranked


def retrieve(plan: QueryPlan, top_k: int | None = None) -> list[RetrievedChunk]:
    top_k = top_k or TOP_K_CHUNKS
    collection = get_chroma_collection()
    query_vec = np.array(embed_query(plan.semantic_query), dtype=np.float32)
    query_embedding = query_vec.tolist()

    candidate_ids, filter_mode = _resolve_candidate_ids(plan)
    if candidate_ids is not None and not candidate_ids:
        return []

    filter_topics = (plan.filters or {}).get("topics")
    filter_lenders = (plan.filters or {}).get("lenders")
    filter_sentiment = (plan.filters or {}).get("sentiment_proxy")

    if candidate_ids is not None and len(candidate_ids) <= MAX_CANDIDATE_RANK:
        ranked = _rank_within_candidates(
            collection,
            query_vec,
            candidate_ids,
            filter_topics,
            filter_lenders,
            filter_sentiment,
        )
    else:
        n_results = min(plan.top_k * 5, 150)
        ranked = _global_chroma_query(
            collection,
            query_embedding,
            n_results,
            candidate_ids,
            filter_topics,
            filter_lenders,
            filter_sentiment,
        )

    if not ranked:
        return []

    scored: list[RetrievedChunk] = []
    for chunk_id, fused, vector_score, meta, doc in ranked:
        with db_session() as conn:
            row = conn.execute(
                "SELECT chunk_text, topics, lenders, sentiment_proxy FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        chunk_text = row["chunk_text"] if row else doc

        if filter_topics and not chunk_user_matches_filter_topics(
            chunk_text, filter_topics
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
                    meta.get("topics", ""),
                    meta.get("lenders", ""),
                    meta.get("sentiment_proxy", "neutral"),
                    filter_topics,
                    filter_lenders,
                    filter_sentiment,
                ),
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)

    # Deduplicate by user_id, keep best chunk per user
    seen_users: set[str] = set()
    deduped: list[RetrievedChunk] = []
    for ch in scored:
        if ch.user_id in seen_users:
            continue
        seen_users.add(ch.user_id)
        deduped.append(ch)
        if len(deduped) >= top_k:
            break

    return deduped


def count_distinct_users(plan: QueryPlan) -> int:
    """Full SQL count — not limited by vector top-k."""
    where, params = build_sql_where(plan)
    sql = f"SELECT COUNT(DISTINCT user_id) FROM chunks WHERE {where}"
    with db_session() as conn:
        row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row else 0


def retrieve_by_keywords(query: str, top_k: int = TOP_K_CHUNKS) -> list[RetrievedChunk]:
    """Fallback when Ollama unavailable — metadata + vector only."""
    return retrieve(QueryPlan.fallback(query), top_k=top_k)

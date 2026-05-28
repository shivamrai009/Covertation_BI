"""Hybrid Retrieval V2 orchestrator."""
from __future__ import annotations

import logging

from src.config import (
    ALLOW_FILTER_RELAXATION_V2,
    BM25_TOP_K,
    DENSE_TOP_K,
    RERANK_CANDIDATES,
    TOP_K_CHUNKS,
)
from src.db import db_session
from src.plan_types import QueryPlan
from src.retrieval_v2.bm25 import bm25_search, build_bm25_index
from src.retrieval_v2.candidates import resolve_candidates
from src.retrieval_v2.contamination import audit_turn, multi_condition_audit
from src.retrieval_v2.dense import dense_search_global
from src.retrieval_v2.evidence import best_chunk_for_user, load_turn_metadata
from src.retrieval_v2.fusion import reciprocal_rank_fusion
from src.retrieval_v2.ranking import aggregate_user_scores
from src.retrieval_v2.reranker import rerank
from src.retrieval_v2.types import RetrievedHit
from src.sql_builder import build_sql_where

logger = logging.getLogger(__name__)


def _all_message_ids() -> set[str]:
    with db_session() as conn:
        rows = conn.execute("SELECT message_id FROM user_turns").fetchall()
    return {r["message_id"] for r in rows}


def retrieve_v2(plan: QueryPlan, top_k: int | None = None, *, cohort_mode: bool = False) -> list[RetrievedHit]:
    top_k = top_k or TOP_K_CHUNKS
    rerank_cap = min(top_k, 800) if cohort_mode else RERANK_CANDIDATES
    build_bm25_index()

    msg_candidates, user_candidates, filter_mode = resolve_candidates(
        plan, allow_relaxation=ALLOW_FILTER_RELAXATION_V2
    )
    if msg_candidates is not None and not msg_candidates:
        return []

    broad_search = msg_candidates is None
    if broad_search:
        msg_candidates = _all_message_ids()

    query = plan.semantic_query or ""
    filter_topics = (plan.filters or {}).get("topics")

    bm25_hits = bm25_search(query, candidate_ids=msg_candidates, top_k=BM25_TOP_K, plan=plan)
    dense_hits = dense_search_global(
        query, candidate_ids=msg_candidates, top_k=DENSE_TOP_K
    )

    fused = reciprocal_rank_fusion([bm25_hits, dense_hits])
    if not fused:
        return []

    fused_ids = [mid for mid, _ in fused[: rerank_cap * 2]]
    meta_by_id = load_turn_metadata(fused_ids)
    bm25_map = dict(bm25_hits)
    dense_map = dict(dense_hits)

    rerank_input = []
    for mid, rrf_score in fused[:rerank_cap]:
        row = meta_by_id.get(mid)
        if not row:
            continue
        rerank_input.append((mid, row["text"]))

    reranked = rerank(query, rerank_input, plan, top_n=min(rerank_cap, len(rerank_input)))
    rerank_map = dict(reranked)

    turn_rows: list[dict] = []
    for mid, rrf_score in fused[:rerank_cap]:
        row = meta_by_id.get(mid)
        if not row:
            continue
        dense_sc = dense_map.get(mid, 0.0)
        rerank_sc = rerank_map.get(mid, 0.0)
        ok_mc, mc_reason, score_mult = multi_condition_audit(row["text"], plan)
        if not ok_mc:
            logger.debug("V2 reject %s: %s", mid, mc_reason)
            continue
        rerank_sc *= score_mult
        min_dense = 0.38 if broad_search and not filter_topics else None
        ok, flags = audit_turn(
            text=row["text"],
            dense_score=dense_sc,
            rrf_score=rrf_score,
            rerank_score=rerank_sc,
            filter_topics=filter_topics,
            min_dense=min_dense,
        )
        if not ok:
            continue
        turn_rows.append(
            {
                "message_id": mid,
                "user_id": row["user_id"],
                "conversation_id": row["conversation_id"],
                "timestamp": row["timestamp"],
                "text": row["text"],
                "topics": row["topics"],
                "lenders": row["lenders"],
                "sentiment_proxy": row["sentiment_proxy"],
                "bm25_score": bm25_map.get(mid, 0.0),
                "dense_score": dense_sc,
                "rrf_score": rrf_score,
                "rerank_score": rerank_sc,
                "contamination_flags": flags,
            }
        )

    user_agg = aggregate_user_scores(turn_rows)
    hits: list[RetrievedHit] = []
    seen: set[str] = set()

    for row in user_agg:
        uid = row["user_id"]
        if uid in seen:
            continue
        seen.add(uid)

        chunk = best_chunk_for_user(uid, row.get("message_id"))
        chunk_id = chunk["chunk_id"] if chunk else ""
        chunk_text = chunk["chunk_text"] if chunk else row.get("text", "")
        start_ts = chunk["start_ts"] if chunk else row.get("timestamp", "")

        hits.append(
            RetrievedHit(
                user_id=uid,
                conversation_id=row.get("conversation_id", ""),
                message_id=row.get("message_id", ""),
                chunk_id=chunk_id,
                start_ts=start_ts,
                chunk_text=chunk_text,
                topics=row.get("topics", "") or (chunk or {}).get("topics", ""),
                lenders=row.get("lenders", "") or (chunk or {}).get("lenders", ""),
                sentiment_proxy=row.get("sentiment_proxy", "neutral"),
                score=row["score"],
                vector_score=row.get("dense_score", 0.0),
                metadata_score=row.get("rrf_score", 0.0),
                bm25_score=row.get("bm25_score", 0.0),
                rrf_score=row.get("rrf_score", 0.0),
                rerank_score=row.get("rerank_score", 0.0),
                hit_count=row.get("hit_count", 1),
                contamination_flags=row.get("contamination_flags", []),
            )
        )
        if len(hits) >= top_k:
            break

    return hits


def count_distinct_users_v2(plan: QueryPlan) -> int:
    """
    Analytics counts stay chunk-aligned (same SQL as V1) until warehouse migration.
    Retrieval ranking uses user_turns; COUNT(DISTINCT) must not inflate on per-message tags.
    """
    from src.retrieval import count_distinct_users

    return count_distinct_users(plan)

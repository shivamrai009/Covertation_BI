"""BM25 + dense RRF hybrid search for semantic_pipeline (user turns)."""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

from src.config import (
    BM25_TOP_K,
    DENSE_TOP_K,
    USE_HYBRID_SEMANTIC,
    USE_SEMANTIC_STAGED_RETRIEVAL,
    effective_min_similarity_threshold,
)
from src.retrieval_v2.bm25 import bm25_search, build_bm25_index
from src.retrieval_v2.dense import dense_search_global
from src.retrieval_v2.evidence import load_turn_metadata
from src.retrieval_v2.fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


def _hit_matches_lender(
    meta: dict,
    lenders: list[str],
    *,
    lender_cohort_prefiltered: bool = False,
) -> bool:
    if not lenders:
        return True
    if lender_cohort_prefiltered:
        return True
    raw = (meta.get("lenders") or "").strip()
    if not raw:
        return False
    found = {p.strip() for p in raw.split(",") if p.strip()}
    return bool(found & set(lenders))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a)) + 1e-9
    nb = float(np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / (na * nb))


def _supplement_lender_conversation_hits(
    sub_query: str,
    floor: float,
    lenders: list[str],
    allowed_user_ids: set[str] | None,
    embedding_fn: Callable[[str], list[float]] | None,
    best_by_user: dict[str, dict],
) -> None:
    """
    User-turn Chroma only indexes user messages; HDFC often appears in assistant replies.
    Score raw messages/chunks that mention the lender for cohort users.
    """
    if not lenders or not allowed_user_ids or embedding_fn is None:
        return

    from src.db import db_session
    from src.entities.lender_registry import expand_lender_sql_patterns

    terms: list[str] = []
    for lender in lenders:
        terms.extend(expand_lender_sql_patterns(lender))
    terms = list(dict.fromkeys(terms))[:4]
    if not terms:
        return

    try:
        q_emb = np.array(embedding_fn(sub_query), dtype=np.float32)
    except Exception as exc:
        logger.warning("Supplement embed failed: %s", exc)
        return

    uid_list = [
        uid
        for uid in allowed_user_ids
        if uid not in best_by_user
        or float(best_by_user[uid].get("score") or 0) < floor + 0.04
    ][:40]
    if not uid_list:
        return

    placeholders = ",".join("?" * len(uid_list))
    like_params = [f"%{t}%" for t in terms]
    scored: list[tuple[float, dict]] = []

    with db_session() as conn:
        chunk_sql = f"""
            SELECT chunk_id, user_id, chunk_text FROM chunks
            WHERE user_id IN ({placeholders})
              AND ({' OR '.join('LOWER(chunk_text) LIKE LOWER(?)' for _ in terms)})
            LIMIT 60
        """
        for row in conn.execute(chunk_sql, (*uid_list, *like_params)).fetchall():
            text = (row["chunk_text"] or "").strip()
            if len(text) < 10:
                continue
            try:
                sim = _cosine_similarity(
                    q_emb, np.array(embedding_fn(text[:2500]), dtype=np.float32)
                )
            except Exception:
                continue
            if sim < floor:
                continue
            scored.append(
                (
                    sim,
                    {
                        "user_id": row["user_id"],
                        "turn_text": text[:1500],
                        "score": round(sim, 4),
                        "chunk_id": row["chunk_id"],
                        "lender": lenders[0],
                        "retrieval": "lender_chunk",
                    },
                )
            )

        msg_sql = f"""
            SELECT message_id, user_id, text FROM messages
            WHERE user_id IN ({placeholders})
              AND TRIM(COALESCE(text, '')) != ''
              AND ({' OR '.join('LOWER(text) LIKE LOWER(?)' for _ in terms)})
            LIMIT 80
        """
        for row in conn.execute(msg_sql, (*uid_list, *like_params)).fetchall():
            text = (row["text"] or "").strip()
            if len(text) < 4:
                continue
            try:
                sim = _cosine_similarity(
                    q_emb, np.array(embedding_fn(text[:2000]), dtype=np.float32)
                )
            except Exception:
                continue
            if sim < floor:
                continue
            scored.append(
                (
                    sim,
                    {
                        "user_id": row["user_id"],
                        "turn_text": text[:1500],
                        "score": round(sim, 4),
                        "chunk_id": row["message_id"],
                        "lender": lenders[0],
                        "retrieval": "lender_message",
                    },
                )
            )

    for _, hit in sorted(scored, key=lambda x: x[0], reverse=True):
        uid = hit["user_id"]
        prev = best_by_user.get(uid)
        if prev is None or hit["score"] > prev["score"]:
            best_by_user[uid] = hit


def hybrid_search_sub_query(
    sub_query: str,
    threshold: float,
    *,
    candidate_message_ids: set[str] | None = None,
    allowed_user_ids: set[str] | None = None,
    lenders: list[str] | None = None,
    chroma_collection=None,
    embedding_fn=None,
    run_supplement: bool = True,
) -> list[dict]:
    """
    Hybrid BM25 + dense with RRF, then per-user best hit above similarity floor.
    Falls back to empty if BM25 index missing and hybrid disabled.
    """
    # Staged retrieval passes a lowered threshold — do not clamp back to global floor.
    global_floor = effective_min_similarity_threshold()
    if USE_SEMANTIC_STAGED_RETRIEVAL and threshold < global_floor:
        floor = threshold
    else:
        floor = max(threshold, global_floor)
    lenders = lenders or []
    lender_cohort = bool(lenders and allowed_user_ids is not None)

    if not USE_HYBRID_SEMANTIC:
        hits = _chroma_only(
            sub_query,
            floor,
            chroma_collection=chroma_collection,
            embedding_fn=embedding_fn,
            allowed_user_ids=allowed_user_ids,
            lenders=lenders,
        )
        return _with_lender_supplement(
            sub_query, floor, lenders, allowed_user_ids, embedding_fn, hits
        )

    try:
        build_bm25_index()
    except Exception as exc:
        logger.warning("BM25 index unavailable, Chroma-only: %s", exc)
        hits = _chroma_only(
            sub_query,
            floor,
            chroma_collection=chroma_collection,
            embedding_fn=embedding_fn,
            allowed_user_ids=allowed_user_ids,
            lenders=lenders,
        )
        return _with_lender_supplement(
            sub_query, floor, lenders, allowed_user_ids, embedding_fn, hits
        )

    bm25_hits = bm25_search(
        sub_query,
        candidate_ids=candidate_message_ids,
        top_k=BM25_TOP_K,
    )
    dense_hits = dense_search_global(
        sub_query,
        candidate_ids=candidate_message_ids,
        top_k=DENSE_TOP_K,
    )
    if not bm25_hits and not dense_hits:
        hits = _chroma_only(
            sub_query,
            floor,
            chroma_collection=chroma_collection,
            embedding_fn=embedding_fn,
            allowed_user_ids=allowed_user_ids,
            lenders=lenders,
        )
        return _with_lender_supplement(
            sub_query, floor, lenders, allowed_user_ids, embedding_fn, hits
        )

    fused = reciprocal_rank_fusion([bm25_hits, dense_hits], weights=[0.5, 0.5])
    if not fused:
        return []

    top_mids = [mid for mid, _ in fused[: max(BM25_TOP_K, DENSE_TOP_K)]]
    meta_by_id = load_turn_metadata(top_mids)

    best_by_user: dict[str, dict] = {}
    for rank, (mid, rrf_score) in enumerate(fused):
        row = meta_by_id.get(mid)
        if not row:
            continue
        uid = row.get("user_id")
        if not uid:
            continue
        if allowed_user_ids is not None and uid not in allowed_user_ids:
            continue
        meta = {
            "user_id": uid,
            "lenders": row.get("lenders") or "",
            "chunk_id": mid,
        }
        if not _hit_matches_lender(meta, lenders, lender_cohort_prefiltered=lender_cohort):
            continue
        # Map RRF rank to pseudo-similarity in [floor, 1.0]
        score = max(floor, min(1.0, 0.55 + 0.45 * (1.0 / (1.0 + rank * 0.05))))
        hit = {
            "user_id": uid,
            "turn_text": row.get("text") or "",
            "score": round(score, 4),
            "chunk_id": mid,
            "lender": (row.get("lenders") or "").split(",")[0].strip()
            or (lenders[0] if lenders else None),
            "retrieval": "hybrid",
            "rrf_score": round(rrf_score, 6),
        }
        prev = best_by_user.get(uid)
        if prev is None or hit["score"] > prev["score"]:
            best_by_user[uid] = hit

    hits = list(best_by_user.values())
    if run_supplement:
        hits = _with_lender_supplement(
            sub_query,
            floor,
            lenders,
            allowed_user_ids,
            embedding_fn,
            hits,
        )
    return hits


def _with_lender_supplement(
    sub_query: str,
    floor: float,
    lenders: list[str],
    allowed_user_ids: set[str] | None,
    embedding_fn: Callable[[str], list[float]] | None,
    hits: list[dict],
) -> list[dict]:
    best_by_user = {h["user_id"]: h for h in hits if h.get("user_id")}
    if lenders and allowed_user_ids:
        _supplement_lender_conversation_hits(
            sub_query,
            floor,
            lenders,
            allowed_user_ids,
            embedding_fn,
            best_by_user,
        )
    return list(best_by_user.values())


def _chroma_only(
    sub_query: str,
    floor: float,
    *,
    chroma_collection,
    embedding_fn,
    allowed_user_ids: set[str] | None,
    lenders: list[str],
) -> list[dict]:
    """Lazy import avoids circular dependency with semantic_pipeline."""
    import importlib

    sp = importlib.import_module("src.semantic_pipeline")
    return sp.search_sub_query(
        sub_query,
        floor,
        embedding_fn=embedding_fn,
        chroma_collection=chroma_collection,
        allowed_user_ids=allowed_user_ids,
        metadata_filters={"lenders": lenders} if lenders else None,
    )

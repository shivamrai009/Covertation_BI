"""BM25 lexical retrieval over user turns."""
from __future__ import annotations

import pickle
from pathlib import Path

from src.config import BM25_CACHE_PATH, BM25_TOP_K
from src.db import db_session
from src.metadata import load_taxonomy, topic_keyword_terms
from src.plan_types import QueryPlan
from src.retrieval_v2.normalize import tokenize_for_bm25

_bm25_index = None


def _load_corpus() -> tuple[list[str], list[str]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT message_id, text FROM user_turns ORDER BY message_id"
        ).fetchall()
    ids = [r["message_id"] for r in rows]
    corpus = [tokenize_for_bm25(r["text"]) for r in rows]
    return ids, corpus


def build_bm25_index(*, force: bool = False) -> dict:
    global _bm25_index
    BM25_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not force and BM25_CACHE_PATH.exists():
        with open(BM25_CACHE_PATH, "rb") as f:
            _bm25_index = pickle.load(f)
        return {"cached": True, "docs": len(_bm25_index["ids"])}

    from rank_bm25 import BM25Okapi

    ids, tokenized = _load_corpus()
    if not ids:
        return {"error": "no user_turns; run scripts/06_build_user_turns.py"}

    bm25 = BM25Okapi(tokenized)
    _bm25_index = {"ids": ids, "bm25": bm25, "tokenized": tokenized}
    with open(BM25_CACHE_PATH, "wb") as f:
        pickle.dump(_bm25_index, f)
    return {"cached": False, "docs": len(ids)}


def _get_index():
    global _bm25_index
    if _bm25_index is None:
        build_bm25_index()
    return _bm25_index


def build_bm25_query_tokens(plan: QueryPlan) -> list[str]:
    """Boost lender/topic tokens ×2 for intersection recall (append, do not replace)."""
    tokens = list(tokenize_for_bm25(plan.semantic_query or ""))
    tax = load_taxonomy()
    filters = plan.filters or {}

    for lender_id in filters.get("lenders") or []:
        for term in (tax.get("lenders") or {}).get(lender_id, []):
            tokens.extend(tokenize_for_bm25(term))
            tokens.extend(tokenize_for_bm25(term))

    for topic_id in filters.get("topics") or []:
        for term in topic_keyword_terms((tax.get("topics") or {}).get(topic_id, []))[:6]:
            tokens.extend(tokenize_for_bm25(term))
            tokens.extend(tokenize_for_bm25(term))

    for q in plan.qualifiers or []:
        tokens.extend(tokenize_for_bm25(q.replace("_", " ")))

    return tokens


def bm25_search(
    query: str,
    *,
    candidate_ids: set[str] | None = None,
    top_k: int | None = None,
    plan: QueryPlan | None = None,
) -> list[tuple[str, float]]:
    """Returns (message_id, bm25_score) sorted desc."""
    top_k = top_k or BM25_TOP_K
    idx = _get_index()
    if not idx or not idx.get("ids"):
        return []

    if plan is not None:
        q_tokens = build_bm25_query_tokens(plan)
    else:
        q_tokens = tokenize_for_bm25(query)
    if not q_tokens:
        return []

    scores = idx["bm25"].get_scores(q_tokens)
    id_to_score = list(zip(idx["ids"], scores))

    if candidate_ids is not None:
        id_to_score = [(mid, s) for mid, s in id_to_score if mid in candidate_ids]

    id_to_score.sort(key=lambda x: x[1], reverse=True)
    return id_to_score[:top_k]

"""Read-only V2 retrieval trace for debugger UI."""
from __future__ import annotations

from src.config import BM25_TOP_K, DENSE_TOP_K, RERANK_CANDIDATES, TOP_K_CHUNKS
from src.plan_types import QueryPlan
from src.retrieval_v2.bm25 import bm25_search, build_bm25_index
from src.retrieval_v2.candidates import resolve_candidates
from src.retrieval_v2.contamination import audit_turn
from src.retrieval_v2.dense import dense_search_global
from src.retrieval_v2.engine import _all_message_ids, retrieve_v2
from src.retrieval_v2.evidence import load_turn_metadata
from src.retrieval_v2.fusion import reciprocal_rank_fusion
from src.retrieval_v2.reranker import rerank_pairs
from src.retrieval_v2.ranking import aggregate_user_scores


def retrieve_v2_debug(plan: QueryPlan, top_k: int | None = None) -> dict:
    top_k = top_k or TOP_K_CHUNKS
    build_bm25_index()
    msg_candidates, _, filter_mode = resolve_candidates(plan, allow_relaxation=False)
    if msg_candidates is not None and not msg_candidates:
        return {"filter_mode": filter_mode, "final": [], "bm25": [], "dense": [], "rrf": [], "rerank": [], "turns": []}
    if msg_candidates is None:
        msg_candidates = _all_message_ids()

    q = plan.semantic_query or ""
    filter_topics = (plan.filters or {}).get("topics")
    bm25_hits = bm25_search(q, candidate_ids=msg_candidates, top_k=BM25_TOP_K)
    dense_hits = dense_search_global(q, candidate_ids=msg_candidates, top_k=DENSE_TOP_K)
    fused = reciprocal_rank_fusion([bm25_hits, dense_hits])
    fused_ids = [mid for mid, _ in fused[: RERANK_CANDIDATES * 2]]
    meta = load_turn_metadata(fused_ids)
    bm25_map, dense_map = dict(bm25_hits), dict(dense_hits)
    rerank_in = [(mid, meta[mid]["text"]) for mid, _ in fused[:RERANK_CANDIDATES] if mid in meta]
    reranked = rerank_pairs(q, rerank_in, top_n=RERANK_CANDIDATES)
    rerank_map = dict(reranked)

    turns = []
    for mid, rrf in fused[:RERANK_CANDIDATES]:
        row = meta.get(mid)
        if not row:
            continue
        ds, rs = dense_map.get(mid, 0.0), rerank_map.get(mid, 0.0)
        ok, flags = audit_turn(text=row["text"], dense_score=ds, rrf_score=rrf, rerank_score=rs, filter_topics=filter_topics)
        turns.append({
            "message_id": mid,
            "user_id": row["user_id"],
            "text": row["text"][:500],
            "bm25_score": bm25_map.get(mid, 0.0),
            "dense_score": ds,
            "rrf_score": rrf,
            "rerank_score": rs,
            "contamination_flags": flags,
            "kept": ok,
        })

    kept_rows = []
    for t in turns:
        if not t["kept"]:
            continue
        mid = t["message_id"]
        row = meta.get(mid, {})
        kept_rows.append({
            "user_id": t["user_id"],
            "message_id": mid,
            "timestamp": row.get("timestamp", ""),
            "bm25_score": t["bm25_score"],
            "dense_score": t["dense_score"],
            "rrf_score": t["rrf_score"],
            "rerank_score": t["rerank_score"],
        })

    final = retrieve_v2(plan, top_k=top_k)
    return {
        "filter_mode": filter_mode,
        "n_candidates": len(msg_candidates),
        "bm25": [{"message_id": m, "score": s} for m, s in bm25_hits[:30]],
        "dense": [{"message_id": m, "score": s} for m, s in dense_hits[:30]],
        "rrf": [{"message_id": m, "score": s} for m, s in fused[:30]],
        "rerank": [{"message_id": m, "score": s} for m, s in reranked[:30]],
        "turns": turns[:30],
        "users": aggregate_user_scores(kept_rows)[:top_k],
        "final": [_hit_dict(h) for h in final],
    }


def _hit_dict(h) -> dict:
    return {
        "user_id": h.user_id,
        "message_id": h.message_id,
        "chunk_id": h.chunk_id,
        "score": h.score,
        "bm25_score": h.bm25_score,
        "dense_score": h.vector_score,
        "rrf_score": h.rrf_score,
        "rerank_score": h.rerank_score,
        "topics": h.topics,
        "lenders": h.lenders,
        "contamination_flags": h.contamination_flags,
        "evidence": h.chunk_text[:2000],
    }

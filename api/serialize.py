from dataclasses import asdict, is_dataclass


def plan_dict(plan) -> dict:
    return {
        "semantic_query": plan.semantic_query,
        "filters": plan.filters or {},
        "time_range": plan.time_range or {},
        "intent": plan.intent,
        "query_type": getattr(plan, "query_type", "SEMANTIC_DISCOVERY"),
        "query_mode": getattr(plan, "query_mode", "semantic_discovery"),
        "analytics": getattr(plan, "analytics", None) or {},
        "planner_backend": plan.planner_backend,
        "sql_preview": plan.sql_preview or "",
        "top_k": plan.top_k,
    }


def hit_dict(c) -> dict:
    return {
        "user_id": c.user_id,
        "conversation_id": getattr(c, "conversation_id", ""),
        "chunk_id": getattr(c, "chunk_id", ""),
        "message_id": getattr(c, "message_id", ""),
        "start_ts": getattr(c, "start_ts", ""),
        "topics": c.topics,
        "lenders": c.lenders,
        "sentiment_proxy": c.sentiment_proxy,
        "score": c.score,
        "vector_score": c.vector_score,
        "metadata_score": getattr(c, "metadata_score", 0),
        "bm25_score": getattr(c, "bm25_score", 0),
        "rrf_score": getattr(c, "rrf_score", 0),
        "rerank_score": getattr(c, "rerank_score", 0),
        "hit_count": getattr(c, "hit_count", 1),
        "contamination_flags": getattr(c, "contamination_flags", []) or [],
        "evidence": (c.chunk_text or "")[:4000],
    }


def result_dict(r) -> dict:
    out = {
        "query": r.query,
        "plan": plan_dict(r.plan),
        "answer": r.answer,
        "total_user_count": r.total_user_count,
        "report": getattr(r, "report", None),
        "results": [hit_dict(c) for c in r.chunks],
    }
    return out

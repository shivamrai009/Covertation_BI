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
        "qualifiers": getattr(plan, "qualifiers", []) or [],
        "must_cooccur": getattr(plan, "must_cooccur", False),
        "user_intent_type": getattr(plan, "user_intent_type", "general_information"),
        "exclude_topics": getattr(plan, "exclude_topics", []) or [],
        "exclude_lenders": getattr(plan, "exclude_lenders", []) or [],
        "relaxation_applied": getattr(plan, "relaxation_applied", []) or [],
        "date_out_of_range": getattr(plan, "date_out_of_range", False),
        "date_warning": getattr(plan, "date_warning", "") or "",
        "include_sensitive": getattr(plan, "include_sensitive", False),
        "query_vague": getattr(plan, "query_vague", False),
        "query_hint": getattr(plan, "query_hint", "") or "",
    }


def hit_dict(c) -> dict:
    full_chunk = (getattr(c, "chunk_text", None) or "")[:4000]
    matched = getattr(c, "matched_user_lines", None) or []
    match_reason = getattr(c, "match_reason", "") or ""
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
        "match_explanation": getattr(c, "match_explanation", None),
        "hit_count": getattr(c, "hit_count", 1),
        "contamination_flags": getattr(c, "contamination_flags", []) or [],
        "match_reason": match_reason,
        "evidence": {
            "matched_lines": list(matched),
            "match_reason": match_reason,
            "full_chunk": full_chunk,
        },
    }


def result_dict(r) -> dict:
    plan = plan_dict(r.plan)
    relaxation = plan.get("relaxation_applied") or []
    report = getattr(r, "report", None) or {}
    out = {
        "query": r.query,
        "plan": plan,
        "answer": r.answer,
        "total_user_count": r.total_user_count,
        "report": report,
        "results": [hit_dict(c) for c in r.chunks],
        "narrative": report.get("narrative", ""),
        "date_warning": getattr(r, "date_warning", None) or plan.get("date_warning") or "",
        "query_hint": report.get("query_hint") or plan.get("query_hint") or "",
    }
    decomp = getattr(r, "decomposition", None)
    if decomp is not None:
        out["decomposition"] = decomp
    semantic_users = getattr(r, "semantic_users", None)
    if semantic_users is not None:
        out["users"] = semantic_users
    rerank_stage = (decomp or {}).get("rerank_stage") if decomp else None
    if rerank_stage:
        out["rerank_stage"] = rerank_stage
    if report.get("zero_hit"):
        out["zero_hit"] = True
    meta_filters = (decomp or {}).get("metadata_filters") if decomp else None
    if meta_filters:
        out["metadata_filters"] = meta_filters
    out["routed_to"] = getattr(r, "routed_to", "semantic")
    out["route_reason"] = getattr(r, "route_reason", "")
    funnel_steps = getattr(r, "funnel_steps", None) or []
    if funnel_steps:
        out["funnel_steps"] = funnel_steps
    if relaxation:
        out["filters_relaxed"] = (
            "Date/sentiment filter dropped — showing nearest matches"
        )
    return out

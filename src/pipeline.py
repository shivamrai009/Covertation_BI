"""End-to-end query pipeline — analytics-first routing."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.answer import generate_answer
from src.analytics.classify import QueryClassification, classify_query
from src.analytics.dashboard import build_dashboard_report
from src.analytics.engines import run_engine
from src.analytics.query_types import (
    ENGINE_ANALYTICS,
    ENGINE_AGGREGATION,
    ENGINE_BEHAVIORAL,
    ENGINE_COMPARISON,
    ENGINE_COMPARATIVE,
    ENGINE_DECOMPOSED,
    ENGINE_FUNNEL,
    ENGINE_SATISFACTION,
    ENGINE_SEMANTIC,
)
from src.plan_utils import apply_vague_query_hint, detect_script
from src.prompt_decomposition import decompose_prompt

_STRUCTURED = frozenset({ENGINE_ANALYTICS, ENGINE_AGGREGATION, ENGINE_BEHAVIORAL, ENGINE_COMPARISON})
from src.analytics.router import apply_analytical_to_plan
from src.analyst_report import report_to_markdown
from src.config import USE_LLM_FOR_ANSWER, USE_PURE_SEMANTIC
from src.query_planner import QueryPlan, plan_query
from src.retrieval import RetrievedChunk
from src.retrieval_v2.types import RetrievedHit


@dataclass
class QueryResult:
    query: str
    plan: QueryPlan
    chunks: list[RetrievedChunk] | list[RetrievedHit]
    answer: str
    total_user_count: int | None = None
    report: dict | None = None
    date_warning: str = ""
    decomposition: dict | None = None
    semantic_users: list[dict] | None = None
    routed_to: str = "semantic"
    route_reason: str = ""
    funnel_steps: list[str] | None = None


def build_decomposition(query: str, plan: QueryPlan, *, prompt_decomp: dict | None = None) -> dict:
    filters = plan.filters or {}
    tr = plan.time_range or {}
    start = (tr.get("start") or "").strip()
    end = (tr.get("end") or "").strip()
    date_range: str | None = None
    if start or end:
        date_range = f"{start} to {end}" if start and end else (start or end)

    relaxation = getattr(plan, "relaxation_applied", None) or []
    planner = getattr(plan, "planner_used", None) or getattr(plan, "planner_backend", "heuristic")
    if planner not in ("gemini", "heuristic"):
        planner = "heuristic"

    sql_preview = getattr(plan, "sql_preview", None) or None
    if sql_preview == "":
        sql_preview = None

    return {
        "original_query": query,
        "planner": planner,
        "semantic_query": plan.semantic_query or query,
        "script_language": getattr(plan, "script_language", None) or detect_script(query),
        "user_intent_type": getattr(plan, "user_intent_type", "general_information"),
        "filters": {
            "topics": list(filters.get("topics") or []),
            "lenders": list(filters.get("lenders") or []),
            "sentiment": filters.get("sentiment_proxy") or None,
            "qualifiers": list(getattr(plan, "qualifiers", None) or []),
            "date_range": date_range,
            "must_cooccur": bool(getattr(plan, "must_cooccur", False)),
        },
        "engine": getattr(plan, "query_mode", None) or getattr(plan, "query_type", "semantic"),
        "sql_preview": sql_preview,
        "warnings": [
            w
            for w in [
                "Date clamped to available data" if getattr(plan, "date_clamped", False) else None,
                "No data for requested date range" if getattr(plan, "date_out_of_range", False) else None,
                f"Filters relaxed: {', '.join(relaxation)}" if relaxation else None,
                "No filters extracted — broad semantic search"
                if not filters.get("topics") and not filters.get("lenders")
                else None,
            ]
            if w
        ],
        "skip_rerank": bool(getattr(plan, "skip_rerank", False)),
        "prompt_decomposition": prompt_decomp
        or getattr(plan, "prompt_decomposition", None)
        or {},
    }


def _empty_date_report(query: str, plan: QueryPlan, response_mode: str) -> dict:
    return build_dashboard_report(
        query,
        plan,
        [],
        query_type=getattr(plan, "query_type", "SEMANTIC_DISCOVERY"),
        engine=getattr(plan, "query_mode", "semantic_discovery"),
        total=0,
        sql_preview=plan.sql_preview or "",
        mode=response_mode,
    )


def _apply_classification(plan: QueryPlan, cl: QueryClassification) -> QueryPlan:
    plan.query_type = cl.query_type
    plan.query_mode = cl.engine
    if cl.analytical:
        plan = apply_analytical_to_plan(plan, cl.analytical)
    if cl.behavioral:
        plan.analytics = {**plan.analytics, "behavioral": cl.behavioral}
    plan.planner_note = (plan.planner_note or "") + f" [{cl.query_type}→{cl.engine}]"
    return plan


def _semantic_users_to_chunks(fused_users: list[dict]) -> list[RetrievedChunk]:
    chunks: list[RetrievedChunk] = []
    for u in fused_users:
        matched = u.get("sub_queries_matched") or []
        best_score = max((m.get("score", 0) for m in matched), default=0.0)
        match_count = u.get("match_count") or len(matched)
        if u.get("credit_score") is not None:
            why = f"Structured fact: credit score {u['credit_score']}"
        else:
            expl = u.get("match_explanation") or {}
            why = expl.get("summary") or (
                f"Matched {match_count} sub-queries · best score {best_score:.2f}"
            )
        turn = u.get("best_turn_text") or ""
        rerank_score = u.get("rerank_score")
        chunk = RetrievedChunk(
            chunk_id=u.get("chunk_id") or u["user_id"],
            user_id=u["user_id"],
            conversation_id="",
            start_ts="",
            chunk_text=turn,
            topics="",
            lenders="",
            sentiment_proxy="neutral",
            score=float(u.get("final_score") or 0),
            vector_score=float(best_score),
            metadata_score=0.0,
            rerank_score=float(rerank_score) if rerank_score is not None else 0.0,
            matched_user_lines=[turn[:200]] if turn else [],
            match_reason=why,
        )
        chunk.sub_queries_matched = matched  # type: ignore[attr-defined]
        chunk.match_explanation = u.get("match_explanation")  # type: ignore[attr-defined]
        chunks.append(chunk)
    return chunks


def _build_query_result_from_router(
    query: str,
    payload: dict,
    *,
    skip_answer_llm: bool = False,
    response_mode: str = "executive",
    comparative_table: list[dict] | None = None,
) -> QueryResult:
    """Turn hybrid router payload into QueryResult + dashboard report."""
    fused_users = payload.get("users") or []
    chunks = _semantic_users_to_chunks(fused_users)
    routed_to = payload.get("routed_to", "semantic")
    route_reason = payload.get("route_reason", "")
    funnel_steps = payload.get("funnel_steps") or []

    plan = QueryPlan.fallback(query)
    if routed_to == "sql_credit_score":
        plan.query_mode = "analytics"
        plan.query_type = "ANALYTICAL"
        plan.planner_backend = "hybrid_router"
        engine = "sql_credit_score"
        query_type = "ANALYTICAL"
    elif routed_to == "funnel":
        plan.query_mode = "funnel"
        plan.query_type = "FUNNEL"
        plan.planner_backend = "hybrid_router"
        engine = "funnel"
        query_type = "FUNNEL"
    elif routed_to == "comparative":
        plan.query_mode = "comparative"
        plan.query_type = "COMPARATIVE"
        plan.planner_backend = "hybrid_router"
        engine = "comparative"
        query_type = "COMPARATIVE"
    else:
        plan.query_mode = "pure_semantic"
        plan.query_type = "PURE_SEMANTIC"
        plan.semantic_query = query
        plan.planner_backend = "semantic_pipeline"
        engine = "pure_semantic"
        query_type = "PURE_SEMANTIC"

    sql_preview = ""
    decomp = payload.get("decomposition")
    if decomp and decomp.get("sub_queries"):
        sq0 = decomp["sub_queries"][0]
        if sq0.get("dimension") == "exact numerical filter":
            sql_preview = sq0.get("query", "")

    total_found = int(payload.get("total_found") or 0)
    zero_hit = bool(payload.get("zero_hit")) or total_found == 0

    report = build_dashboard_report(
        query,
        plan,
        chunks,
        query_type=query_type,
        engine=engine,
        total=total_found,
        sql_preview=sql_preview,
        mode=response_mode,
        comparative_table=comparative_table,
        funnel_steps=funnel_steps if funnel_steps else None,
    )
    if zero_hit:
        filters_note = ""
        meta = payload.get("metadata_filters") or {}
        lenders = meta.get("lenders") or []
        if lenders:
            filters_note = f" Hard lender filter: **{', '.join(lenders)}**."
        min_sim = payload.get("min_similarity_threshold")
        floor_note = f" Minimum similarity: **{min_sim}**." if min_sim else ""
        report["zero_hit"] = True
        report["executive_summary"] = (
            f"**0** users matched your criteria for: *{query}*. "
            f"No conversations met all required semantic dimensions and similarity thresholds."
            f"{filters_note}{floor_note}"
        )
        report["narrative"] = (
            "Candidates were retrieved per sub-query but none passed cross-encoder rerank "
            "and precision checks (see retrieval_debug in decomposition)."
        )
        report["insights"] = [
            "Try broadening the query or check decomposition.retrieval_debug for rejection reasons.",
            "For lender+product queries, users must pass rerank score or show product phrases in evidence.",
        ]

    backend = payload.get("retrieval_backend", "")
    if routed_to == "sql_credit_score":
        report["narrative"] = (
            f"Found {payload.get('total_found', 0)} users via structured credit-score filter "
            f"({route_reason or 'SQL on fact_credit_scores'})."
        )
    elif routed_to == "funnel":
        report["narrative"] = (
            f"Found {payload.get('total_found', 0)} users matching both funnel steps "
            f"({backend or 'semantic'} retrieval)."
        )
    elif routed_to == "comparative" and not zero_hit:
        report["narrative"] = (
            f"Found {total_found} users via semantic search, "
            f"grouped by lender for comparison."
        )
    elif not zero_hit:
        report["narrative"] = (
            f"Found {total_found} users via weighted semantic similarity "
            f"across {len((decomp or {}).get('sub_queries') or [])} sub-queries "
            f"({backend or 'chroma'} + Gemini embeddings)."
        )

    if comparative_table and not zero_hit:
        labeled = sum(int(r.get("user_count") or 0) for r in comparative_table)
        total = payload.get("total_found") or len(chunks)
        top = comparative_table[0]
        report["executive_summary"] = (
            f"**{top.get('group_label', '?')}** leads among lenders in this result set "
            f"({top.get('user_count', 0)} of {labeled} users with a known lender"
            + (f", {total} retrieved via semantic search" if total else "")
            + f") for: *{query}*."
        )

    if skip_answer_llm or not USE_LLM_FOR_ANSWER:
        answer = report_to_markdown(report)
    else:
        answer = generate_answer(query, plan, chunks)

    return QueryResult(
        query=query,
        plan=plan,
        chunks=chunks,
        answer=answer,
        total_user_count=payload.get("total_found"),
        report=report,
        decomposition=decomp,
        semantic_users=fused_users,
        routed_to=routed_to,
        route_reason=route_reason,
        funnel_steps=funnel_steps or None,
    )


FUNNEL_TRIGGERS = re.compile(
    r"\band then\b|\bfollowed by\b|\bthen asked\b|\bphir\b(?!\s+bhi)|\buske baad\b",
    re.IGNORECASE,
)


def _run_pure_semantic(
    query: str,
    *,
    skip_answer_llm: bool = False,
    response_mode: str = "executive",
) -> QueryResult:
    from src.analytics.engines import group_by_lender, run_credit_score_query
    from src.semantic_pipeline import (
        decompose_query,
        detect_fusion_mode,
        detect_query_type,
        get_gemini_client,
        run_semantic_pipeline,
    )

    query_type = detect_query_type(query)
    gemini_client = get_gemini_client()

    if query_type == "numerical":
        score_match = re.search(r"\d+", query)
        threshold = int(score_match.group()) if score_match else None
        ql = query.lower()
        direction = (
            "below"
            if re.search(r"\b(below|less|under|low|poor|bad|kam|kharab)\b", ql)
            else "above"
        )
        payload = run_credit_score_query(threshold=threshold, direction=direction, query=query)
        return _build_query_result_from_router(
            query, payload, skip_answer_llm=skip_answer_llm, response_mode=response_mode
        )

    if query_type == "funnel":
        parts = FUNNEL_TRIGGERS.split(query, maxsplit=1)
        if len(parts) == 2:
            q1, q2 = parts[0].strip(), parts[1].strip()
            r1 = run_semantic_pipeline(q1, gemini_client=gemini_client, fusion_mode="union")
            r2 = run_semantic_pipeline(q2, gemini_client=gemini_client, fusion_mode="union")
            ids1 = {u["user_id"] for u in r1.get("users") or []}
            ids2 = {u["user_id"] for u in r2.get("users") or []}
            intersection = ids1 & ids2
            fused = [u for u in r1.get("users") or [] if u["user_id"] in intersection]
            payload = {
                "users": fused,
                "total_found": len(fused),
                "decomposition": r1.get("decomposition"),
                "retrieval_backend": r1.get("retrieval_backend"),
                "routed_to": "funnel",
                "funnel_steps": [q1, q2],
                "funnel_counts": {
                    "step1": len(ids1),
                    "step2": len(ids2),
                    "intersection": len(fused),
                },
                "route_reason": (
                    f"Found {len(fused)} users matching both: '{q1}' AND '{q2}'"
                ),
            }
            return _build_query_result_from_router(
                query, payload, skip_answer_llm=skip_answer_llm, response_mode=response_mode
            )

    if query_type == "comparative":
        decomposition = decompose_query(query, gemini_client, comparative=True)
        payload = run_semantic_pipeline(
            query,
            gemini_client=gemini_client,
            fusion_mode="union",
            decomposition=decomposition,
        )
        payload["routed_to"] = "comparative"
        payload["route_reason"] = "Comparative grouping by lender after semantic retrieval"
        comparative_table = group_by_lender(payload.get("users") or [])
        return _build_query_result_from_router(
            query,
            payload,
            skip_answer_llm=skip_answer_llm,
            response_mode=response_mode,
            comparative_table=comparative_table,
        )

    payload = run_semantic_pipeline(query, gemini_client=gemini_client)
    payload["routed_to"] = "semantic"
    return _build_query_result_from_router(
        query, payload, skip_answer_llm=skip_answer_llm, response_mode=response_mode
    )


def run_query(
    query: str,
    use_planner: bool = True,
    ollama_model: str | None = None,
    skip_answer_llm: bool = False,
    response_mode: str = "executive",
) -> QueryResult:
    del ollama_model

    if USE_PURE_SEMANTIC:
        return _run_pure_semantic(
            query,
            skip_answer_llm=skip_answer_llm,
            response_mode=response_mode,
        )

    # 1) Classify structured queries before planner (avoids topic=credit_score misroute)
    classification = classify_query(query, None)

    if classification.engine in _STRUCTURED:
        plan = QueryPlan.fallback(query)
    elif use_planner:
        try:
            plan = plan_query(query)
        except Exception:
            plan = QueryPlan.fallback(query)
        classification = classify_query(query, plan)
    else:
        plan = QueryPlan.fallback(query)
        classification = classify_query(query, plan)

    plan = _apply_classification(plan, classification)
    plan = apply_vague_query_hint(plan, engine=classification.engine)

    prompt_decomp = decompose_prompt(query, plan, engine=classification.engine)
    plan.prompt_decomposition = prompt_decomp.to_dict()
    if prompt_decomp.decomposed and len(prompt_decomp.subtasks) > 1:
        classification.engine = ENGINE_DECOMPOSED
        classification.query_type = "DECOMPOSED"
        plan.query_mode = ENGINE_DECOMPOSED
        plan.query_type = "DECOMPOSED"

    decomposition = build_decomposition(query, plan, prompt_decomp=plan.prompt_decomposition)

    if getattr(plan, "date_out_of_range", False):
        warning = getattr(plan, "date_warning", "") or "No data for requested date range."
        report = _empty_date_report(query, plan, response_mode)
        report["date_warning"] = warning
        return QueryResult(
            query=query,
            plan=plan,
            chunks=[],
            answer=warning,
            total_user_count=0,
            report=report,
            date_warning=warning,
            decomposition=decomposition,
        )

    # 3) Execute correct engine
    result = run_engine(classification, plan, query)
    chunks = result.hits
    total_user_count = result.total
    if result.sql_preview:
        plan.sql_preview = result.sql_preview
    if result.prompt_subtask_stats:
        plan.prompt_decomposition = {
            **(plan.prompt_decomposition or {}),
            "subtask_stats": result.prompt_subtask_stats,
        }
        decomposition = build_decomposition(query, plan, prompt_decomp=plan.prompt_decomposition)

    report = build_dashboard_report(
        query,
        plan,
        chunks,
        query_type=classification.query_type,
        engine=classification.engine,
        total=total_user_count,
        sql_preview=plan.sql_preview or "",
        mode=response_mode,
        comparative_table=result.comparative_table or None,
        funnel_users=result.funnel_users or None,
        funnel_steps=result.funnel_steps or None,
        satisfaction_fallback=result.satisfaction_fallback,
    )

    if skip_answer_llm or not USE_LLM_FOR_ANSWER:
        answer = report_to_markdown(report)
    else:
        answer = generate_answer(query, plan, chunks)

    return QueryResult(
        query=query,
        plan=plan,
        chunks=chunks,
        answer=answer,
        total_user_count=total_user_count,
        report=report,
        date_warning=getattr(plan, "date_warning", "") or "",
        decomposition=decomposition,
    )

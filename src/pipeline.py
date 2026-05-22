"""End-to-end query pipeline — analytics-first routing."""
from __future__ import annotations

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
    ENGINE_SATISFACTION,
)

_STRUCTURED = frozenset({ENGINE_ANALYTICS, ENGINE_AGGREGATION, ENGINE_BEHAVIORAL, ENGINE_COMPARISON})
from src.analytics.router import apply_analytical_to_plan
from src.analyst_report import report_to_markdown
from src.config import USE_LLM_FOR_ANSWER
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


def _apply_classification(plan: QueryPlan, cl: QueryClassification) -> QueryPlan:
    plan.query_type = cl.query_type
    plan.query_mode = cl.engine
    if cl.analytical:
        plan = apply_analytical_to_plan(plan, cl.analytical)
    if cl.behavioral:
        plan.analytics = {**plan.analytics, "behavioral": cl.behavioral}
    plan.planner_note = (plan.planner_note or "") + f" [{cl.query_type}→{cl.engine}]"
    return plan


def run_query(
    query: str,
    use_planner: bool = True,
    ollama_model: str | None = None,
    skip_answer_llm: bool = False,
    response_mode: str = "executive",
) -> QueryResult:
    del ollama_model

    # 1) Classify structured queries before planner (avoids topic=credit_score misroute)
    classification = classify_query(query, None)

    if classification.engine in _STRUCTURED | {ENGINE_SATISFACTION}:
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

    # 3) Execute correct engine
    result = run_engine(classification, plan, query)
    chunks = result.hits
    total_user_count = result.total
    if result.sql_preview:
        plan.sql_preview = result.sql_preview

    report = build_dashboard_report(
        query,
        plan,
        chunks,
        query_type=classification.query_type,
        engine=classification.engine,
        total=total_user_count,
        sql_preview=plan.sql_preview or "",
        mode=response_mode,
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
    )

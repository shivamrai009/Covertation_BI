"""Dispatch classified queries to the correct engine."""
from __future__ import annotations

from dataclasses import dataclass

from src.analytics.classify import QueryClassification
from src.analytics.execute import AnalyticalUserRow, count_analytical, execute_analytical, explain_analytical_sql
from src.analytics.hits import analytical_rows_to_hits, behavioral_rows_to_hits
from src.analytics.query_types import (
    ENGINE_AGGREGATION,
    ENGINE_ANALYTICS,
    ENGINE_BEHAVIORAL,
    ENGINE_COMPARISON,
    ENGINE_COUNT,
    ENGINE_COHORT,
    ENGINE_SATISFACTION,
    ENGINE_SEMANTIC,
)
from src.analytics.satisfaction import execute_satisfaction
from src.analytics.sql_builder import credit_score_delta_sql, reopen_count_sql
from src.cohort_retrieval import count_matching_users, retrieve_cohort_v1
from src.config import LIST_USER_LIMIT, USE_RETRIEVAL_V2
from src.db import db_session
from src.plan_types import QueryPlan
from src.retrieval_bridge import count_users, retrieve


@dataclass
class EngineResult:
    hits: list
    total: int | None
    sql_preview: str = ""


def _execute_comparison(plan) -> list[AnalyticalUserRow]:
    f = plan.filters[0]
    sql, params = credit_score_delta_sql(f.value)
    with db_session() as conn:
        rows = conn.execute(sql + " LIMIT 5000", params).fetchall()
    return [
        AnalyticalUserRow(
            user_id=r["user_id"],
            score=int(r["score"]),
            old_score=r["old_score"],
            ts=r["ts"],
            message_id=r["message_id"],
            snippet=r["snippet"] or "",
            confidence=float(r["confidence"]),
        )
        for r in rows
    ]


def _execute_behavioral(spec: dict) -> list:
    if spec.get("metric") != "reopen_count":
        return []
    sql, params = reopen_count_sql(spec["value"])
    with db_session() as conn:
        try:
            rows = conn.execute(sql + " LIMIT 5000", params).fetchall()
        except Exception:
            return []
    return list(rows)


def run_engine(
    classification: QueryClassification,
    plan: QueryPlan,
    query: str,
) -> EngineResult:
    eng = classification.engine

    if eng == ENGINE_ANALYTICS and classification.analytical:
        a = classification.analytical
        a.sql = explain_analytical_sql(a)
        rows = execute_analytical(a)
        return EngineResult(analytical_rows_to_hits(rows), count_analytical(a), a.sql)

    if eng == ENGINE_AGGREGATION and classification.analytical:
        a = classification.analytical
        a.sql = explain_analytical_sql(a)
        total = count_analytical(a)
        rows = execute_analytical(a, limit=25)
        return EngineResult(analytical_rows_to_hits(rows), total, a.sql)

    if eng == ENGINE_COMPARISON and classification.analytical:
        rows = _execute_comparison(classification.analytical)
        classification.analytical.sql = classification.analytical.description
        return EngineResult(
            analytical_rows_to_hits(rows),
            len(rows),
            classification.analytical.description,
        )

    if eng == ENGINE_BEHAVIORAL:
        rows = _execute_behavioral(classification.behavioral)
        hits = behavioral_rows_to_hits(rows, query)
        return EngineResult(hits, len(rows), f"reopen_count > {classification.behavioral.get('value')}")

    if eng == ENGINE_COUNT:
        total = count_users(plan)
        hits = retrieve(plan, top_k=5, query_text=query)
        from src.sql_builder import explain_count_sql
        return EngineResult(hits, total, explain_count_sql(plan))

    if eng == ENGINE_SATISFACTION:
        hits, total = execute_satisfaction(query)
        return EngineResult(hits, total, "message_text ~ positive satisfaction patterns")

    if eng == ENGINE_COHORT:
        if USE_RETRIEVAL_V2:
            from src.retrieval_v2.cohort import count_matching_users_v2, retrieve_cohort_v2

            try:
                total = count_matching_users_v2(plan)
            except Exception:
                total = count_matching_users(plan)
            hits = retrieve_cohort_v2(plan, max_users=LIST_USER_LIMIT)
        else:
            total = count_matching_users(plan)
            hits = retrieve_cohort_v1(plan, max_users=LIST_USER_LIMIT)
        return EngineResult(hits, total, plan.sql_preview or "")

    # semantic_discovery / discovery / trend
    hits = retrieve(plan, query_text=query)
    total = count_users(plan) if hasattr(plan, "filters") else None
    return EngineResult(hits, total, plan.sql_preview or "")

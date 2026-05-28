"""Dispatch classified queries to the correct engine."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.analytics.classify import QueryClassification
from src.analytics.decomposed_retrieval import execute_decomposed_retrieval
from src.analytics.comparative import build_comparative_table
from src.analytics.execute import AnalyticalUserRow, count_analytical, execute_analytical, explain_analytical_sql
from src.analytics.funnel import execute_funnel
from src.analytics.hits import analytical_rows_to_hits, behavioral_rows_to_hits
from src.analytics.query_types import (
    ENGINE_AGGREGATION,
    ENGINE_ANALYTICS,
    ENGINE_BEHAVIORAL,
    ENGINE_COMPARATIVE,
    ENGINE_COMPARISON,
    ENGINE_COUNT,
    ENGINE_COHORT,
    ENGINE_DECOMPOSED,
    ENGINE_FUNNEL,
    ENGINE_SATISFACTION,
    ENGINE_SEMANTIC,
)
from src.analytics.satisfaction import execute_satisfaction
from src.analytics.sql_builder import credit_score_delta_sql, reopen_count_sql
from src.cohort_retrieval import count_matching_users, retrieve_cohort_v1
from src.config import LIST_USER_LIMIT, TOP_K_CHUNKS, USE_RETRIEVAL_V2
from src.db import db_session
from src.plan_types import QueryPlan
from src.retrieval_bridge import count_users, retrieve


@dataclass
class EngineResult:
    hits: list
    total: int | None
    sql_preview: str = ""
    comparative_table: list[dict] = field(default_factory=list)
    funnel_users: list[dict] = field(default_factory=list)
    funnel_steps: list[str] = field(default_factory=list)
    satisfaction_fallback: bool = False
    prompt_subtask_stats: list[dict] = field(default_factory=list)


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
        hits, total, sql_label = execute_satisfaction(query, plan)
        if total == 0:
            hits = retrieve(plan, query_text=query)
            total = len({getattr(h, "user_id", "") for h in hits if getattr(h, "user_id", "")}) or len(hits)
            return EngineResult(
                hits,
                total or None,
                f"{sql_label}; fallback=semantic",
                satisfaction_fallback=True,
            )
        return EngineResult(hits, total, sql_label)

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

    if eng == ENGINE_COMPARATIVE:
        hits = retrieve(plan, top_k=TOP_K_CHUNKS, query_text=query)
        table = build_comparative_table(query, plan, hits) if hits else []
        total = len({getattr(h, "user_id", "") for h in hits if getattr(h, "user_id", "")})
        return EngineResult(
            hits=hits,
            total=total or None,
            sql_preview=plan.sql_preview or "",
            comparative_table=table,
        )

    if eng == ENGINE_DECOMPOSED:
        decomp = getattr(plan, "prompt_decomposition", None) or {}
        hits, stats, preview = execute_decomposed_retrieval(plan, decomp, query)
        total = len({getattr(h, "user_id", "") for h in hits if getattr(h, "user_id", "")})
        return EngineResult(
            hits,
            total or None,
            preview,
            prompt_subtask_stats=stats,
        )

    if eng == ENGINE_FUNNEL:
        funnel_users, funnel_steps = execute_funnel(
            query,
            plan,
            funnel_steps=classification.funnel_steps,
            top_k=TOP_K_CHUNKS,
        )
        hits = retrieve(plan, top_k=min(20, TOP_K_CHUNKS), query_text=query)
        uid_set = {r["user_id"] for r in funnel_users}
        if uid_set:
            hits = [h for h in hits if getattr(h, "user_id", "") in uid_set] or hits[:10]
        return EngineResult(
            hits=hits,
            total=len(funnel_users) or None,
            sql_preview=plan.sql_preview or "",
            funnel_users=funnel_users,
            funnel_steps=funnel_steps,
        )

    # semantic_discovery / discovery / trend
    hits = retrieve(plan, query_text=query)
    total = count_users(plan) if hasattr(plan, "filters") else None
    return EngineResult(hits, total, plan.sql_preview or "")


def run_credit_score_query(threshold: int | None, direction: str, query: str) -> dict:
    """
    Direct SQL on fact_credit_scores. No vector retrieval.
    direction: 'below' | 'above'
    """
    op = "<" if direction == "below" else ">"
    order = "ASC" if direction == "below" else "DESC"
    empty_msg = "fact_credit_scores table missing or empty — run scripts/07_extract_signals.py"
    sql_label = f"SELECT user_id, score FROM fact_credit_scores WHERE score {op} {threshold}"

    try:
        with db_session() as conn:
            if threshold is not None:
                rows = conn.execute(
                    f"""
                    SELECT user_id, score
                    FROM fact_credit_scores
                    WHERE score {op} ?
                    ORDER BY score {order}
                    """,
                    (threshold,),
                ).fetchall()
                sql_label = (
                    f"SELECT user_id, score FROM fact_credit_scores WHERE score {op} {threshold}"
                )
            else:
                rows = conn.execute(
                    f"""
                    SELECT user_id, score FROM fact_credit_scores
                    ORDER BY score {order} LIMIT 30
                    """
                ).fetchall()
                sql_label = f"SELECT user_id, score FROM fact_credit_scores ORDER BY score {order} LIMIT 30"
    except Exception:
        return {
            "users": [],
            "total_found": 0,
            "routed_to": "sql_credit_score",
            "route_reason": empty_msg,
            "decomposition": {
                "original_query": query,
                "intent_summary": empty_msg,
                "language": "sql",
                "threshold": threshold or 0,
                "sub_queries": [
                    {
                        "id": 1,
                        "query": sql_label if threshold is not None else empty_msg,
                        "weight": 1.0,
                        "dimension": "exact numerical filter",
                        "hits_count": 0,
                    }
                ],
            },
        }

    users = [
        {
            "user_id": r["user_id"],
            "final_score": None,
            "credit_score": r["score"],
            "match_count": 1,
            "best_turn_text": f"Credit score: {r['score']}",
        }
        for r in rows
    ]
    th_label = threshold if threshold is not None else "N/A"
    return {
        "users": users[:30],
        "total_found": len(rows),
        "routed_to": "sql_credit_score",
        "route_reason": f"Numerical threshold detected (score {direction} {th_label})",
        "decomposition": {
            "original_query": query,
            "intent_summary": f"SQL: credit score {direction} {th_label}",
            "language": "sql",
            "threshold": threshold if threshold is not None else 0.0,
            "sub_queries": [
                {
                    "id": 1,
                    "query": sql_label,
                    "weight": 1.0,
                    "dimension": "exact numerical filter",
                    "hits_count": len(rows),
                }
            ],
        },
    }


def _primary_lender_label(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if not s or s == "[]":
        return ""
    return s.split(",")[0].strip()


def _lenders_for_user_ids(user_ids: list[str]) -> dict[str, str]:
    """Map user_id → primary lender from user_turns, then chunks."""
    if not user_ids:
        return {}
    out: dict[str, str] = {}
    placeholders = ",".join("?" * len(user_ids))
    lender_filter = "TRIM(lenders) != '' AND TRIM(lenders) != '[]'"
    try:
        with db_session() as conn:
            ut_sql = f"""
                SELECT user_id, MIN(lenders) AS lenders
                FROM user_turns
                WHERE user_id IN ({placeholders}) AND {lender_filter}
                GROUP BY user_id
            """
            for row in conn.execute(ut_sql, user_ids).fetchall():
                label = _primary_lender_label(row["lenders"])
                if label:
                    out[row["user_id"]] = label
            ch_sql = f"""
                SELECT user_id, MIN(lenders) AS lenders
                FROM chunks
                WHERE user_id IN ({placeholders}) AND {lender_filter}
                GROUP BY user_id
            """
            for row in conn.execute(ch_sql, user_ids).fetchall():
                uid = row["user_id"]
                if uid in out:
                    continue
                label = _primary_lender_label(row["lenders"])
                if label:
                    out[uid] = label
    except Exception:
        pass
    return out


def group_by_lender(users: list) -> list:
    """Group fused semantic users by lender, return ranked table."""
    from collections import defaultdict

    groups: dict[str, list[str]] = defaultdict(list)
    user_ids = [u.get("user_id") for u in users if u.get("user_id")]
    lender_by_user = _lenders_for_user_ids(user_ids)

    for u in users:
        uid = u.get("user_id", "")
        raw = u.get("lender") or lender_by_user.get(uid)
        lender = _primary_lender_label(raw)
        if not lender or lender in ("Unknown",):
            continue
        groups[lender].append(uid)

    return sorted(
        [
            {"group_label": k, "user_count": len(v), "sample_users": v[:3]}
            for k, v in groups.items()
        ],
        key=lambda x: x["user_count"],
        reverse=True,
    )

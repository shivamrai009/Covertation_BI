"""Build SQLite WHERE clause from query plan (transparent, no LLM at retrieval)."""
from __future__ import annotations

from src.metadata import load_taxonomy
from src.plan_types import QueryPlan


def _must_cooccur(plan: QueryPlan) -> bool:
    if getattr(plan, "must_cooccur", False):
        return True
    return bool((plan.filters or {}).get("must_cooccur"))


def _relaxation_vs_base(base: QueryPlan, plan: QueryPlan) -> list[str]:
    """Labels for filters dropped in plan relative to base (strict)."""
    applied: list[str] = []
    bf = base.filters or {}
    pf = plan.filters or {}
    if bf.get("sentiment_proxy") and not pf.get("sentiment_proxy"):
        applied.append("sentiment")
    if base.time_range and not plan.time_range:
        applied.append("dates")
    return applied


def _exclude_lender_terms(lender_id: str) -> list[str]:
    tax = load_taxonomy()
    terms = list((tax.get("lenders") or {}).get(lender_id) or [])
    if lender_id not in terms:
        terms.append(lender_id.replace("_", " "))
    return terms


def _append_excludes(
    clauses: list[str],
    params: list,
    plan: QueryPlan,
    *,
    table: str,
) -> None:
    filters = plan.filters or {}
    exclude_topics = list(getattr(plan, "exclude_topics", None) or []) or list(
        filters.get("exclude_topics") or []
    )
    exclude_lenders = list(getattr(plan, "exclude_lenders", None) or []) or list(
        filters.get("exclude_lenders") or []
    )
    id_col = "message_id" if table == "user_turns" else "chunk_id"
    text_col = "text" if table == "user_turns" else "chunk_text"

    for lender_id in exclude_lenders:
        for term in _exclude_lender_terms(lender_id):
            clauses.append(f"{text_col} NOT LIKE ?")
            params.append(f"%{term}%")

    for topic_id in exclude_topics:
        if table == "user_turns":
            clauses.append("topics NOT LIKE ?")
            params.append(f"%{topic_id}%")
        else:
            clauses.append(
                "chunk_id NOT IN (SELECT chunk_id FROM chunks WHERE topics LIKE ?)"
            )
            params.append(f"%{topic_id}%")


def _append_sensitive_filter(clauses: list[str], plan: QueryPlan, *, table: str) -> None:
    intent = getattr(plan, "user_intent_type", "general_information") or ""
    if getattr(plan, "include_sensitive", False):
        return
    if intent in ("escalation_complaint", "complaint_dispute"):
        return
    if table == "user_turns":
        clauses.append(
            "user_id NOT IN (SELECT DISTINCT user_id FROM chunks WHERE sensitive_content = 1)"
        )
    else:
        clauses.append("(sensitive_content = 0 OR sensitive_content IS NULL)")


def build_sql_where(
    plan: QueryPlan,
    *,
    table: str = "chunks",
    base_plan: QueryPlan | None = None,
) -> tuple[str, list, list[str]]:
    """
    Returns (where_clause, params, relaxation_applied).
    Pass base_plan when building SQL for a relaxed attempt vs the original strict plan.
    """
    filters = plan.filters or {}
    topics = filters.get("topics") or []
    lenders = filters.get("lenders") or []
    sentiment = filters.get("sentiment_proxy")
    tr = plan.time_range or {}

    if table == "user_turns":
        ts_col = "timestamp"
    else:
        ts_col_start, ts_col_end = "start_ts", "end_ts"

    clauses = ["1=1"]
    params: list = []

    if topics:
        topic_clauses = [f"topics LIKE ?" for _ in topics]
        params.extend(f"%{t}%" for t in topics)
        clauses.append(f"({' OR '.join(topic_clauses)})")

    if lenders:
        lender_clauses = [f"lenders LIKE ?" for _ in lenders]
        params.extend(f"%{l}%" for l in lenders)
        clauses.append(f"({' OR '.join(lender_clauses)})")

    if sentiment and sentiment != "any":
        clauses.append("sentiment_proxy = ?")
        params.append(sentiment)

    if tr.get("start"):
        if table == "user_turns":
            clauses.append(f"{ts_col} >= ?")
        else:
            clauses.append(f"{ts_col_start} >= ?")
        params.append(tr["start"])
    if tr.get("end"):
        if table == "user_turns":
            clauses.append(f"{ts_col} <= ?")
        else:
            clauses.append(f"{ts_col_end} <= ?")
        params.append(f"{tr['end']} 23:59:59")

    if _must_cooccur(plan) and topics and lenders and table == "chunks":
        ut_where, ut_params, _ = build_sql_where(plan, table="user_turns", base_plan=base_plan)
        clauses.append(f"user_id IN (SELECT DISTINCT user_id FROM user_turns WHERE {ut_where})")
        params.extend(ut_params)

    _append_excludes(clauses, params, plan, table=table)
    _append_sensitive_filter(clauses, plan, table=table)

    relaxation_applied: list[str] = []
    if base_plan is not None:
        relaxation_applied = _relaxation_vs_base(base_plan, plan)
    elif getattr(plan, "relaxation_applied", None):
        relaxation_applied = list(plan.relaxation_applied)

    return " AND ".join(clauses), params, relaxation_applied


def iter_relaxed_plans(plan: QueryPlan) -> list[tuple[QueryPlan, str]]:
    """Progressive filter relaxation (mirrors retrieval._plan_with_relaxed_filters)."""
    from copy import deepcopy

    attempts: list[tuple[QueryPlan, str]] = [(plan, "strict")]
    current = plan

    if (plan.filters or {}).get("sentiment_proxy"):
        f2 = dict(plan.filters or {})
        f2["sentiment_proxy"] = None
        p2 = deepcopy(plan)
        p2.filters = f2
        current = p2
        attempts.append((current, "no_sentiment"))

    if plan.time_range:
        p3 = deepcopy(current)
        p3.time_range = {}
        attempts.append((p3, "no_dates"))

    return attempts


def _count_sql_matches(plan: QueryPlan, *, table: str = "chunks") -> int:
    from src.db import db_session

    where, params, _ = build_sql_where(plan, table=table)
    id_col = "message_id" if table == "user_turns" else "chunk_id"
    sql = f"SELECT COUNT(DISTINCT {id_col}) FROM {table} WHERE {where}"
    with db_session() as conn:
        row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row else 0


def resolve_filter_relaxation(plan: QueryPlan) -> list[str]:
    """
    Which filters were dropped so SQL returns candidates (sentiment / dates).
    Does not run retrieval — used for API transparency.
    """
    if not (plan.filters or {}).get("topics") and not (plan.filters or {}).get("lenders"):
        if not (plan.filters or {}).get("sentiment_proxy") and not plan.time_range:
            return []

    attempts = iter_relaxed_plans(plan)
    strict_plan, _ = attempts[0]
    if _count_sql_matches(strict_plan) > 0:
        return []

    applied: list[str] = []
    for attempt_plan, label in attempts[1:]:
        if _count_sql_matches(attempt_plan) <= 0:
            continue
        if label == "no_sentiment" and (plan.filters or {}).get("sentiment_proxy"):
            applied.append("sentiment")
        if label == "no_dates" and plan.time_range:
            applied.append("dates")
        return applied
    return applied


def explain_plan_sql(plan: QueryPlan) -> str:
    where, params, relaxation = build_sql_where(plan)
    extra = f"  relaxation={relaxation}" if relaxation else ""
    if plan.intent == "count":
        return (
            f"SELECT COUNT(DISTINCT user_id) AS user_count FROM chunks WHERE {where}"
            f"  -- params: {params}{extra}"
        )
    return f"SELECT * FROM chunks WHERE {where}  -- params: {params}{extra}"


def explain_count_sql(plan: QueryPlan) -> str:
    return explain_plan_sql(plan)

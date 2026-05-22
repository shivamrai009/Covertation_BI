"""Build SQLite WHERE clause from query plan (transparent, no LLM at retrieval)."""
from __future__ import annotations

from src.plan_types import QueryPlan


def build_sql_where(plan: QueryPlan, *, table: str = "chunks") -> tuple[str, list]:
    """Returns (where_clause, params). table: chunks | user_turns."""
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

    filter_parts = []
    if topics:
        topic_clauses = [f"topics LIKE ?" for _ in topics]
        params.extend(f"%{t}%" for t in topics)
        filter_parts.append(f"({' OR '.join(topic_clauses)})")

    if lenders:
        lender_clauses = [f"lenders LIKE ?" for _ in lenders]
        params.extend(f"%{l}%" for l in lenders)
        filter_parts.append(f"({' OR '.join(lender_clauses)})")

    if filter_parts:
        clauses.append(f"({' OR '.join(filter_parts)})")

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

    return " AND ".join(clauses), params


def explain_plan_sql(plan: QueryPlan) -> str:
    where, params = build_sql_where(plan)
    if plan.intent == "count":
        return (
            f"SELECT COUNT(DISTINCT user_id) AS user_count FROM chunks WHERE {where}"
            f"  -- params: {params}"
        )
    return f"SELECT * FROM chunks WHERE {where}  -- params: {params}"


def explain_count_sql(plan: QueryPlan) -> str:
    return explain_plan_sql(plan)

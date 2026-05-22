"""Execute analytical queries against structured fact tables."""
from __future__ import annotations

from dataclasses import dataclass

from src.analytics.sql_builder import credit_score_sql, latest_scores_subquery
from src.analytics.types import AnalyticalPlan, MetricFilter
from src.db import db_session


@dataclass
class AnalyticalUserRow:
    user_id: str
    score: int
    old_score: int | None
    ts: str
    message_id: str
    snippet: str
    confidence: float


def explain_analytical_sql(plan: AnalyticalPlan) -> str:
    sql, params = credit_score_sql(plan.filters)
    if not sql:
        return ""
    for p in params:
        sql = sql.replace("?", repr(p), 1)
    return sql


def execute_analytical(plan: AnalyticalPlan, *, limit: int = 5000) -> list[AnalyticalUserRow]:
    sql, params = credit_score_sql(plan.filters)
    if not sql:
        return []
    plan.sql = explain_analytical_sql(plan)
    with db_session() as conn:
        rows = conn.execute(sql + f" LIMIT {int(limit)}", params).fetchall()
    return [_row(r) for r in rows]


def count_analytical(plan: AnalyticalPlan) -> int:
    f = next((x for x in plan.filters if x.metric == "credit_score"), None)
    if not f:
        return 0
    from src.analytics.sql_builder import _op

    sql = f"""
        SELECT COUNT(*)
        FROM fact_credit_scores f
        INNER JOIN ({latest_scores_subquery()}) latest
          ON f.user_id = latest.user_id AND f.ts = latest.max_ts
        WHERE f.score {_op(f.operator)} ?
    """
    with db_session() as conn:
        try:
            return int(conn.execute(sql.strip(), [f.value]).fetchone()[0])
        except Exception:
            return 0


def _row(r) -> AnalyticalUserRow:
    return AnalyticalUserRow(
        user_id=r["user_id"],
        score=int(r["score"]),
        old_score=r["old_score"],
        ts=r["ts"],
        message_id=r["message_id"],
        snippet=r["snippet"] or "",
        confidence=float(r["confidence"]),
    )


def score_stats_for_users(user_ids: list[str]) -> dict:
    if not user_ids:
        return {"avg": None, "median": None}
    placeholders = ",".join("?" * len(user_ids))
    sql = f"""
        SELECT f.score FROM fact_credit_scores f
        INNER JOIN ({latest_scores_subquery()}) latest
          ON f.user_id = latest.user_id AND f.ts = latest.max_ts
        WHERE f.user_id IN ({placeholders})
    """
    with db_session() as conn:
        try:
            scores = sorted(int(r[0]) for r in conn.execute(sql, user_ids).fetchall())
        except Exception:
            return {"avg": None, "median": None}
    if not scores:
        return {"avg": None, "median": None}
    mid = len(scores) // 2
    median = scores[mid] if len(scores) % 2 else (scores[mid - 1] + scores[mid]) / 2
    return {"avg": round(sum(scores) / len(scores), 1), "median": median}

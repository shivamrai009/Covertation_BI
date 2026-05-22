"""SQL for structured fact tables."""
from __future__ import annotations

from src.analytics.types import AnalyticalPlan, MetricFilter


def _op(op: str) -> str:
    return {"lt": "<", "lte": "<=", "gt": ">", "gte": ">=", "eq": "="}[op]


def latest_scores_subquery() -> str:
    return """
        SELECT user_id, MAX(ts) AS max_ts
        FROM fact_credit_scores
        GROUP BY user_id
    """


def credit_score_sql(filters: list[MetricFilter]) -> tuple[str, list]:
    f = next((x for x in filters if x.metric == "credit_score"), None)
    if not f:
        return "", []
    sql = f"""
        SELECT f.user_id, f.score, f.old_score, f.ts, f.message_id, f.snippet, f.confidence
        FROM fact_credit_scores f
        INNER JOIN ({latest_scores_subquery()}) latest
          ON f.user_id = latest.user_id AND f.ts = latest.max_ts
        WHERE f.score {_op(f.operator)} ?
        ORDER BY f.score ASC
    """
    return sql.strip(), [f.value]


def credit_score_delta_sql(min_drop: float) -> tuple[str, list]:
    sql = f"""
        SELECT f.user_id, f.score, f.old_score, f.ts, f.message_id, f.snippet, f.confidence
        FROM fact_credit_scores f
        WHERE f.old_score IS NOT NULL AND (f.old_score - f.score) >= ?
        ORDER BY (f.old_score - f.score) DESC
    """
    return sql.strip(), [min_drop]


def reopen_count_sql(min_count: float) -> tuple[str, list]:
    sql = """
        SELECT user_id, reopen_count, escalation_count, lenders, topics, last_active
        FROM conversation_metrics
        WHERE reopen_count > ?
        ORDER BY reopen_count DESC
    """
    return sql.strip(), [min_count]

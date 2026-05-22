"""Normalize query plans against actual indexed data bounds."""
from __future__ import annotations

from src.db import db_session
from src.plan_types import QueryPlan

_DATA_BOUNDS: tuple[str, str] | None = None


def get_data_date_bounds() -> tuple[str, str]:
    global _DATA_BOUNDS
    if _DATA_BOUNDS is not None:
        return _DATA_BOUNDS
    with db_session() as conn:
        row = conn.execute(
            "SELECT MIN(DATE(start_ts)) AS mn, MAX(DATE(end_ts)) AS mx FROM chunks"
        ).fetchone()
    if not row or not row["mn"]:
        _DATA_BOUNDS = ("2026-05-01", "2026-05-31")
    else:
        _DATA_BOUNDS = (row["mn"], row["mx"])
    return _DATA_BOUNDS


def normalize_plan(plan: QueryPlan) -> QueryPlan:
    """Clamp LLM date ranges to dates that exist in chunks.db."""
    data_min, data_max = get_data_date_bounds()
    tr = dict(plan.time_range or {})
    start = (tr.get("start") or "").strip()
    end = (tr.get("end") or "").strip()

    # Do not treat full-dataset dates as a SQL cohort filter unless the query asked for dates.
    if not start and not end:
        tr = {}
    else:
        start = start or data_min
        end = end or data_max
        if start > data_max or end < data_min:
            tr = {"start": data_min, "end": data_max}
        else:
            tr = {
                "start": max(start, data_min),
                "end": min(end, data_max),
            }

    plan.time_range = tr
    from src.sql_builder import explain_plan_sql

    plan.sql_preview = explain_plan_sql(plan)
    return plan

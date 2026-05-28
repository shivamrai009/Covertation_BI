"""Normalize query plans against actual indexed data bounds."""
from __future__ import annotations

import re

from src.analytics.satisfaction import VAGUE_QUERY_HINT
from src.db import db_session
from src.plan_types import QueryPlan


_DATA_BOUNDS: tuple[str, str] | None = None

_HINGLISH_MARKERS = frozenset(
    {"kya", "hai", "mein", "ka", "ki", "ko", "chahiye", "lena", "karo", "wala"}
)


def detect_script(query: str) -> str:
    if any("\u0900" <= c <= "\u097F" for c in query):
        return "devanagari"
    if any("\u0C00" <= c <= "\u0C7F" for c in query):
        return "telugu"
    tokens = query.lower().split()
    if sum(1 for t in tokens if t in _HINGLISH_MARKERS) >= 2:
        return "hinglish"
    return "english"


def apply_skip_rerank(plan: QueryPlan, query: str) -> QueryPlan:
    plan.skip_rerank = detect_script(query) != "english"
    return plan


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


_DB_YEARS: set[str] | None = None


def apply_explicit_query_years(plan: QueryPlan, query: str) -> QueryPlan:
    """When the user names a calendar year, prefer that over planner-clamped dates."""
    years = set(re.findall(r"\b(20\d{2})\b", query or ""))
    if not years:
        return plan
    ys = sorted(years)
    plan.time_range = {"start": f"{ys[0]}-01-01", "end": f"{ys[-1]}-12-31"}
    return plan


def get_db_years() -> set[str]:
    global _DB_YEARS
    if _DB_YEARS is not None:
        return _DB_YEARS
    with db_session() as conn:
        rows = conn.execute(
            "SELECT DISTINCT strftime('%Y', start_ts) AS y FROM chunks WHERE start_ts IS NOT NULL"
        ).fetchall()
    _DB_YEARS = {str(r["y"]) for r in rows if r["y"]}
    if not _DB_YEARS:
        data_min, _ = get_data_date_bounds()
        _DB_YEARS = {data_min[:4]}
    return _DB_YEARS


def _requested_years(tr: dict) -> set[str]:
    years: set[str] = set()
    for key in ("start", "end"):
        val = (tr.get(key) or "").strip()
        if len(val) >= 4:
            years.add(val[:4])
    return years


def normalize_plan(plan: QueryPlan) -> QueryPlan:
    """Clamp dates; sync qualifiers / must_cooccur for retrieval."""
    if getattr(plan, "date_out_of_range", False):
        plan.time_range = {}
        return plan

    plan.date_out_of_range = False
    plan.date_warning = ""

    data_min, data_max = get_data_date_bounds()
    tr = dict(plan.time_range or {})
    start = (tr.get("start") or "").strip()
    end = (tr.get("end") or "").strip()

    if not start and not end:
        plan.time_range = {}
    else:
        requested_years = _requested_years(tr)
        db_years = get_db_years()
        if requested_years and not requested_years.issubset(db_years):
            missing = ", ".join(sorted(requested_years - db_years))
            plan.date_out_of_range = True
            plan.date_warning = (
                f"No data for {missing}. Dataset covers: {', '.join(sorted(db_years))}."
            )
            plan.time_range = {}
        else:
            start = start or data_min
            end = end or data_max
            if start > data_max or end < data_min:
                plan.date_out_of_range = True
                plan.date_warning = (
                    f"No data for requested range. Dataset covers: {data_min} to {data_max}."
                )
                plan.time_range = {}
            else:
                plan.time_range = {
                    "start": max(start, data_min),
                    "end": min(end, data_max),
                }

    filters = dict(plan.filters or {})
    if filters.get("must_cooccur") is not None:
        plan.must_cooccur = bool(filters.pop("must_cooccur"))
    if not plan.qualifiers and filters.get("qualifiers"):
        plan.qualifiers = list(filters.pop("qualifiers"))

    if not getattr(plan, "exclude_topics", None) and filters.get("exclude_topics"):
        plan.exclude_topics = list(filters.pop("exclude_topics"))
    if not getattr(plan, "exclude_lenders", None) and filters.get("exclude_lenders"):
        plan.exclude_lenders = list(filters.pop("exclude_lenders"))
    if plan.exclude_topics:
        filters["exclude_topics"] = list(plan.exclude_topics)
    if plan.exclude_lenders:
        filters["exclude_lenders"] = list(plan.exclude_lenders)

    topics = filters.get("topics") or []
    lenders = filters.get("lenders") or []
    if topics and lenders and not plan.must_cooccur:
        plan.must_cooccur = True

    plan.filters = filters
    from src.sql_builder import explain_plan_sql, resolve_filter_relaxation

    plan.relaxation_applied = resolve_filter_relaxation(plan)
    plan.sql_preview = explain_plan_sql(plan)
    return plan


def is_plan_vague(plan: QueryPlan) -> bool:
    """True when the plan has no SQL cohort filters — semantic-only search."""
    filters = plan.filters or {}
    if filters.get("topics") or filters.get("lenders"):
        return False
    if filters.get("sentiment_proxy") not in (None, "", "any"):
        return False
    if plan.exclude_topics or plan.exclude_lenders:
        return False
    return True


def _is_sentiment_only_filter(plan: QueryPlan) -> bool:
    filters = plan.filters or {}
    return (
        filters.get("sentiment_proxy") in ("positive", "negative")
        and not filters.get("topics")
        and not filters.get("lenders")
    )


def apply_vague_query_hint(plan: QueryPlan, *, engine: str) -> QueryPlan:
    if engine in ("semantic_discovery", "discovery") and is_plan_vague(plan):
        plan.query_vague = True
        plan.query_hint = VAGUE_QUERY_HINT
    else:
        plan.query_vague = False
        plan.query_hint = ""
    return plan

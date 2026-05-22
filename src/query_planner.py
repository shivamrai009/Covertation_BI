"""Query planning: Gemini (preferred) → heuristic fallback."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta

from src.config import gemini_api_key, reload_env
from src.metadata import load_taxonomy
from src.plan_types import QueryPlan
from src.plan_utils import get_data_date_bounds, normalize_plan
from src.sql_builder import explain_plan_sql

logger = logging.getLogger(__name__)

_COUNT_RE = re.compile(
    r"\b(how many|number of|count of|total)\b.*\b(users?|customers?)\b"
    r"|\b(users?|customers?)\b.*\b(count|total)\b"
    r"|\bhow many\b",
    re.I,
)


def _detect_intent(query: str) -> str:
    q = query.strip().lower()
    if _COUNT_RE.search(q):
        return "count"
    if re.search(r"\b(count|total)\b", q) and re.search(r"\buser", q):
        return "count"
    return "list_users"


def _fallback_plan(query: str) -> QueryPlan:
    plan = QueryPlan(
        semantic_query=_heuristic_semantic_query(query),
        filters=_heuristic_filters(query),
        time_range=_heuristic_time_range(query),
        top_k=20,
        intent=_detect_intent(query),
        planner_backend="heuristic",
    )
    plan = normalize_plan(plan)
    plan.sql_preview = explain_plan_sql(plan)
    return plan


QueryPlan.fallback = staticmethod(_fallback_plan)  # type: ignore[attr-defined]


def _heuristic_semantic_query(query: str) -> str:
    q = query.lower()
    extra: list[str] = []
    if "home loan" in q or "home loans" in q:
        extra.extend(["home loan", "housing loan", "घर loan", "गृह ऋण"])
    if "emi" in q:
        extra.extend(["emi", "किस्त", "installment"])
    if "settlement" in q:
        extra.extend(["settlement", "समझौता"])
    if "sbi" in q:
        extra.append("SBI")
    if extra:
        return f"{query} {' '.join(extra)}"
    return query


def _heuristic_filters(query: str) -> dict:
    tax = load_taxonomy()
    q = query.lower()
    topics: list[str] = []
    lenders: list[str] = []

    for topic_id, terms in (tax.get("topics") or {}).items():
        for term in terms:
            if term.lower() in q:
                topics.append(topic_id)
                break

    for lender_id, terms in (tax.get("lenders") or {}).items():
        for term in terms:
            if term.lower() in q:
                lenders.append(lender_id)
                break

    sentiment = None
    if re.search(r"\b(frustrat|angry|harass|threat)\w*\b", q):
        sentiment = "negative"

    return {"topics": topics, "lenders": lenders, "sentiment_proxy": sentiment}


def _heuristic_time_range(query: str) -> dict:
    data_min, data_max = get_data_date_bounds()
    q = query.lower()
    end_dt = datetime.strptime(data_max, "%Y-%m-%d")

    if "last week" in q or "past week" in q:
        start_dt = end_dt - timedelta(days=7)
    elif "yesterday" in q:
        start_dt = end_dt - timedelta(days=1)
    elif "today" in q:
        start_dt = end_dt
    elif "last month" in q:
        start_dt = end_dt - timedelta(days=30)
    else:
        return {"start": data_min, "end": data_max}

    data_start = datetime.strptime(data_min, "%Y-%m-%d")
    start_dt = max(start_dt, data_start)
    return {
        "start": start_dt.strftime("%Y-%m-%d"),
        "end": data_max,
    }


def plan_query(query: str, model: str | None = None) -> QueryPlan:
    del model
    reload_env()
    api_key = gemini_api_key()

    if api_key:
        try:
            from src.gemini_planner import plan_query_gemini

            plan = plan_query_gemini(query)
            plan.planner_backend = "gemini"
            plan = normalize_plan(plan)
            if not plan.sql_preview:
                plan.sql_preview = explain_plan_sql(plan)
            return plan
        except Exception as exc:
            logger.warning("Gemini planner failed: %s", exc)

    plan = QueryPlan.fallback(query)
    plan.planner_note = (
        "Using local heuristic planner"
        + ("" if api_key else " (set a valid GEMINI_API_KEY in .env and restart Streamlit)")
    )
    return plan

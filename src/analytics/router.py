"""Apply classification to query plan."""
from __future__ import annotations

from src.analytics.types import AnalyticalPlan
from src.plan_types import QueryPlan


def apply_analytical_to_plan(plan: QueryPlan, analytical: AnalyticalPlan) -> QueryPlan:
    plan.analytics = {
        "filters": [
            {"metric": f.metric, "operator": f.operator, "value": f.value, "value2": f.value2}
            for f in analytical.filters
        ],
        "description": analytical.description,
        "sql": analytical.sql,
    }
    if analytical.filters and analytical.filters[0].metric == "credit_score":
        ft = plan.filters or {}
        topics = ft.get("topics") or []
        if topics == ["credit_score"] or (len(topics) == 1 and "credit" in str(topics[0])):
            plan.filters = {**ft, "topics": []}
    return plan


def route_query(query: str, plan: QueryPlan | None = None):
    """Backward compat — prefer classify_query()."""
    from src.analytics.classify import classify_query
    return classify_query(query, plan).analytical

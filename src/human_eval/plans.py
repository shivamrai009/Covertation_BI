"""Oracle query plans for benchmark items (isolates retrieval from planner)."""
from __future__ import annotations

from src.plan_types import QueryPlan
from src.plan_utils import normalize_plan


def plan_from_benchmark(item: dict) -> QueryPlan:
    plan = QueryPlan(
        semantic_query=item["query"],
        filters={},
        time_range={},
        top_k=int(item.get("top_k", 50)),
        intent=item.get("intent", "list_users"),
        planner_backend="benchmark_oracle",
    )
    if item.get("expected_topics"):
        plan.filters["topics"] = list(item["expected_topics"])
    if item.get("expected_lenders"):
        plan.filters["lenders"] = list(item["expected_lenders"])
    if item.get("expected_sentiment"):
        plan.filters["sentiment_proxy"] = item["expected_sentiment"]
    if item.get("time_range"):
        plan.time_range = dict(item["time_range"])
    return normalize_plan(plan)

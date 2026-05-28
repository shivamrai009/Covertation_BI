"""Classify NL query → type + engine BEFORE retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.analytics.funnel import parse_funnel_queries
from src.analytics.parser.constraints import describe_filters, parse_metric_filters
from src.analytics.parser.patterns import (
    is_count_query,
    is_discovery_query,
    is_trend_query,
    parse_behavioral_filter,
    parse_delta_filter,
    parse_user_id,
)
from src.analytics.satisfaction import query_mentions_sentiment
from src.analytics.query_types import (
    AGGREGATION,
    ANALYTICAL,
    BEHAVIORAL,
    COMPARISON,
    COMPARATIVE,
    COUNT,
    COHORT,
    DISCOVERY,
    DRILLDOWN,
    ENGINE_AGGREGATION,
    ENGINE_ANALYTICS,
    ENGINE_BEHAVIORAL,
    ENGINE_COMPARATIVE,
    ENGINE_COMPARISON,
    ENGINE_COUNT,
    ENGINE_COHORT,
    ENGINE_DRILLDOWN,
    ENGINE_FUNNEL,
    ENGINE_SATISFACTION,
    ENGINE_SEMANTIC,
    FUNNEL,
    SEMANTIC_DISCOVERY,
    TREND,
)
from src.analytics.types import AnalyticalPlan, MetricFilter
from src.cohort_retrieval import has_sql_cohort
from src.plan_types import QueryPlan

_PRODUCT_HINT_RE = re.compile(
    r"\b("
    r"home loan|personal loan|credit card|emi|loan|noc|hdfc|sbi|icici|axis|"
    r"settlement|balance transfer|topup|top.?up|billing|statement"
    r")\b",
    re.I,
)

_COMPARATIVE_RE = re.compile(
    r"\b("
    r"which lender|which bank|which product|"
    r"most common|top\s*3|top\s*5|rank by|"
    r"compare|breakdown by|how many per"
    r")\b",
    re.I,
)


@dataclass
class QueryClassification:
    query_type: str
    engine: str
    analytical: AnalyticalPlan | None = None
    behavioral: dict = field(default_factory=dict)
    user_id: str | None = None
    use_semantic_evidence: bool = False
    funnel_steps: list[str] = field(default_factory=list)


def _is_comparative_query(q: str) -> bool:
    return bool(_COMPARATIVE_RE.search(q))


def _is_sentiment_only_filter(plan: QueryPlan) -> bool:
    filters = plan.filters or {}
    return (
        filters.get("sentiment_proxy") in ("positive", "negative")
        and not filters.get("topics")
        and not filters.get("lenders")
    )


def _query_has_product_hint(q: str) -> bool:
    return bool(_PRODUCT_HINT_RE.search(q))


def _is_pure_sentiment_query(q: str, plan: QueryPlan | None) -> bool:
    if plan and has_sql_cohort(plan):
        return False
    if _query_has_product_hint(q):
        return False
    if query_mentions_sentiment(q):
        return True
    return bool(plan and (plan.filters or {}).get("sentiment_proxy") in ("positive", "negative"))


def classify_query(query: str, plan: QueryPlan | None = None) -> QueryClassification:
    q = query.strip()
    uid = parse_user_id(q)
    if uid:
        return QueryClassification(DRILLDOWN, ENGINE_DRILLDOWN, user_id=uid)

    metric_filters = parse_metric_filters(q)
    behavioral = parse_behavioral_filter(q)
    delta = parse_delta_filter(q)

    if metric_filters:
        qt = AGGREGATION if is_count_query(q) else ANALYTICAL
        desc = describe_filters(metric_filters)
        return QueryClassification(
            qt,
            ENGINE_ANALYTICS if qt == ANALYTICAL else ENGINE_AGGREGATION,
            analytical=AnalyticalPlan(query_mode=qt.lower(), filters=metric_filters, description=desc),
        )

    if delta:
        f = MetricFilter("credit_score_delta", delta["operator"], delta["value"])
        return QueryClassification(
            COMPARISON,
            ENGINE_COMPARISON,
            analytical=AnalyticalPlan(query_mode="comparison", filters=[f], description=f"score drop > {int(delta['value'])}"),
        )

    if behavioral:
        return QueryClassification(
            BEHAVIORAL,
            ENGINE_BEHAVIORAL,
            behavioral=behavioral,
        )

    if is_count_query(q):
        return QueryClassification(COUNT, ENGINE_COUNT)

    if is_trend_query(q):
        return QueryClassification(TREND, ENGINE_SEMANTIC, use_semantic_evidence=True)

    if plan and has_sql_cohort(plan):
        if _is_sentiment_only_filter(plan) and query_mentions_sentiment(q):
            return QueryClassification(DISCOVERY, ENGINE_SATISFACTION)
        return QueryClassification(COHORT, ENGINE_COHORT)

    if _is_pure_sentiment_query(q, plan):
        return QueryClassification(DISCOVERY, ENGINE_SATISFACTION)

    if _is_comparative_query(q):
        return QueryClassification(COMPARATIVE, ENGINE_COMPARATIVE, use_semantic_evidence=True)

    funnel_parts = parse_funnel_queries(q)
    if funnel_parts:
        return QueryClassification(
            FUNNEL,
            ENGINE_FUNNEL,
            use_semantic_evidence=True,
            funnel_steps=[funnel_parts[0], funnel_parts[1]],
        )

    if is_discovery_query(q):
        return QueryClassification(DISCOVERY, ENGINE_SEMANTIC, use_semantic_evidence=True)

    return QueryClassification(SEMANTIC_DISCOVERY, ENGINE_SEMANTIC, use_semantic_evidence=True)

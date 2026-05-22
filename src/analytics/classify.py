"""Classify NL query → type + engine BEFORE retrieval."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.analytics.parser.constraints import describe_filters, parse_metric_filters
from src.analytics.parser.patterns import (
    is_count_query,
    is_discovery_query,
    is_satisfaction_query,
    is_trend_query,
    parse_behavioral_filter,
    parse_delta_filter,
    parse_user_id,
)
from src.analytics.query_types import (
    AGGREGATION,
    ANALYTICAL,
    BEHAVIORAL,
    COMPARISON,
    COUNT,
    COHORT,
    DISCOVERY,
    DRILLDOWN,
    ENGINE_AGGREGATION,
    ENGINE_ANALYTICS,
    ENGINE_BEHAVIORAL,
    ENGINE_COMPARISON,
    ENGINE_COUNT,
    ENGINE_COHORT,
    ENGINE_DRILLDOWN,
    ENGINE_SATISFACTION,
    ENGINE_SEMANTIC,
    SEMANTIC_DISCOVERY,
    TREND,
)
from src.analytics.types import AnalyticalPlan, MetricFilter
from src.cohort_retrieval import has_sql_cohort
from src.plan_types import QueryPlan


@dataclass
class QueryClassification:
    query_type: str
    engine: str
    analytical: AnalyticalPlan | None = None
    behavioral: dict = field(default_factory=dict)
    user_id: str | None = None
    use_semantic_evidence: bool = False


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

    if is_satisfaction_query(q):
        return QueryClassification(DISCOVERY, ENGINE_SATISFACTION)

    if is_count_query(q):
        return QueryClassification(COUNT, ENGINE_COUNT)

    if is_trend_query(q):
        return QueryClassification(TREND, ENGINE_SEMANTIC, use_semantic_evidence=True)

    if plan and has_sql_cohort(plan):
        return QueryClassification(COHORT, ENGINE_COHORT)

    if is_discovery_query(q):
        return QueryClassification(DISCOVERY, ENGINE_SEMANTIC, use_semantic_evidence=True)

    return QueryClassification(SEMANTIC_DISCOVERY, ENGINE_SEMANTIC, use_semantic_evidence=True)

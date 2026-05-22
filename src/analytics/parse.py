"""Backward-compat re-exports."""
from src.analytics.parser.constraints import describe_filters as _describe, parse_metric_filters
from src.analytics.types import AnalyticalPlan, MetricFilter


def parse_analytical_plan(query: str) -> AnalyticalPlan | None:
    filters = parse_metric_filters(query)
    if not filters:
        return None
    from src.analytics.parser.patterns import is_count_query
    mode = "aggregation" if is_count_query(query) else "analytical"
    return AnalyticalPlan(query_mode=mode, filters=filters, description=_describe(filters))

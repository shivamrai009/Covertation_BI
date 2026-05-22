from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MetricFilter:
    metric: str  # credit_score
    operator: str  # lt, lte, gt, gte, eq, between
    value: float
    value2: float | None = None


@dataclass
class AnalyticalPlan:
    query_mode: str  # analytical | aggregation | retrieval | hybrid
    filters: list[MetricFilter] = field(default_factory=list)
    sql: str = ""
    description: str = ""

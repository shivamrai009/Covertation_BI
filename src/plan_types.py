"""Query plan dataclass shared across planner, retrieval, and UI."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QueryPlan:
    semantic_query: str
    filters: dict = field(default_factory=dict)
    time_range: dict = field(default_factory=dict)
    top_k: int = 20
    intent: str = "list_users"
    query_type: str = "SEMANTIC_DISCOVERY"
    query_mode: str = "semantic_discovery"  # engine id
    analytics: dict = field(default_factory=dict)
    planner_backend: str = "fallback"
    sql_preview: str = ""
    planner_note: str = ""

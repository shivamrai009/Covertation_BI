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
    qualifiers: list[str] = field(default_factory=list)
    must_cooccur: bool = False
    user_intent_type: str = "general_information"
    exclude_topics: list[str] = field(default_factory=list)
    exclude_lenders: list[str] = field(default_factory=list)
    relaxation_applied: list[str] = field(default_factory=list)
    skip_rerank: bool = False
    include_sensitive: bool = False
    date_out_of_range: bool = False
    date_warning: str = ""
    query_vague: bool = False
    query_hint: str = ""
    prompt_decomposition: dict = field(default_factory=dict)

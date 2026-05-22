from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str
    use_planner: bool = True
    top_k: Optional[int] = None
    mode: str = "executive"  # executive | analyst | investigation


class DebugRequest(BaseModel):
    query: str
    use_planner: bool = True
    system: str = "v2"


class EvalSubmitRequest(BaseModel):
    annotator: str
    query_id: str
    labels: dict[str, dict]
    comment: str = ""


class PlanOut(BaseModel):
    semantic_query: str
    filters: dict = Field(default_factory=dict)
    time_range: dict = Field(default_factory=dict)
    intent: str
    planner_backend: str
    sql_preview: str = ""

"""Retrieval V2 result types (compatible with legacy RetrievedChunk consumers)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TurnScore:
    message_id: str
    user_id: str
    conversation_id: str
    timestamp: str
    text: str
    topics: str
    lenders: str
    sentiment_proxy: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


@dataclass
class RetrievedHit:
    """User-level retrieval result with evidence from chunks."""

    user_id: str
    conversation_id: str
    message_id: str
    chunk_id: str
    start_ts: str
    chunk_text: str
    topics: str
    lenders: str
    sentiment_proxy: str
    score: float
    vector_score: float
    metadata_score: float
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    hit_count: int = 1
    contamination_flags: list[str] = field(default_factory=list)

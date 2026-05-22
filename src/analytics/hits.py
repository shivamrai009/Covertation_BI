"""Convert analytical SQL rows to retrieval-shaped hits for evidence/report."""
from __future__ import annotations

from src.analytics.execute import AnalyticalUserRow
from src.retrieval import RetrievedChunk


def analytical_rows_to_hits(rows: list[AnalyticalUserRow]) -> list[RetrievedChunk]:
    hits: list[RetrievedChunk] = []
    for i, r in enumerate(rows):
        hits.append(
            RetrievedChunk(
                chunk_id=r.message_id or f"analytical-{r.user_id}",
                user_id=r.user_id,
                conversation_id="",
                start_ts=r.ts,
                chunk_text=r.snippet or f"Score {r.score}",
                topics="credit_score",
                lenders="",
                sentiment_proxy="neutral",
                score=1.0 - i * 0.0001,
                vector_score=0.0,
                metadata_score=float(r.confidence),
            )
        )
    return hits


def behavioral_rows_to_hits(rows: list, query: str) -> list[RetrievedChunk]:
    hits: list[RetrievedChunk] = []
    for i, r in enumerate(rows):
        hits.append(
            RetrievedChunk(
                chunk_id=f"behavioral-{r['user_id']}",
                user_id=r["user_id"],
                conversation_id="",
                start_ts=r["last_active"],
                chunk_text=f"reopen_count={r['reopen_count']}",
                topics=r["topics"] or "",
                lenders=r["lenders"] or "",
                sentiment_proxy="neutral",
                score=1.0 - i * 0.0001,
                vector_score=0.0,
                metadata_score=1.0,
            )
        )
    return hits

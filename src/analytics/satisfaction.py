"""Users expressing positive satisfaction in messages (structured text match)."""
from __future__ import annotations

import re

from src.analytics.parser.patterns import SATISFACTION_RE
from src.db import db_session
from src.retrieval import RetrievedChunk

_ASSIST_RE = re.compile(r"assist|support|help|answered|resolved|agent", re.I)


def execute_satisfaction(query: str, *, limit: int = 5000) -> tuple[list[RetrievedChunk], int]:
    qlow = query.lower()
    want_assist = bool(_ASSIST_RE.search(qlow))

    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT message_id, user_id, conversation_id, timestamp, text
            FROM messages WHERE sender = 'user'
            ORDER BY timestamp DESC
            """
        ).fetchall()

    seen: set[str] = set()
    hits: list[RetrievedChunk] = []
    for row in rows:
        text = row["text"] or ""
        if not SATISFACTION_RE.search(text):
            continue
        if want_assist:
            has_assist_ctx = bool(_ASSIST_RE.search(text))
            is_thanks = bool(re.search(r"\bthank", text, re.I))
            if not has_assist_ctx and not is_thanks:
                continue
            if is_thanks and not has_assist_ctx and len(text) > 400:
                continue  # skip long auto-ack templates without support context
        uid = row["user_id"]
        if uid in seen:
            continue
        seen.add(uid)
        hits.append(
            RetrievedChunk(
                chunk_id=row["message_id"],
                user_id=uid,
                conversation_id=row["conversation_id"],
                start_ts=row["timestamp"],
                chunk_text=text[:500],
                topics="",
                lenders="",
                sentiment_proxy="neutral",
                score=1.0,
                vector_score=0.0,
                metadata_score=1.0,
            )
        )
        if len(hits) >= limit:
            break

    return hits, len(hits)

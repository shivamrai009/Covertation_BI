"""Attach chunk evidence for each retrieved user turn."""
from __future__ import annotations

from src.db import db_session


def best_chunk_for_user(user_id: str, message_id: str | None = None) -> dict | None:
    """Pick chunk containing message_id, else latest chunk for user."""
    with db_session() as conn:
        if message_id:
            row = conn.execute(
                """
                SELECT c.chunk_id, c.conversation_id, c.start_ts, c.chunk_text,
                       c.topics, c.lenders, c.sentiment_proxy
                FROM chunks c
                JOIN chunk_messages cm ON cm.chunk_id = c.chunk_id
                WHERE cm.message_id = ? AND c.user_id = ?
                ORDER BY c.start_ts DESC
                LIMIT 1
                """,
                (message_id, user_id),
            ).fetchone()
            if row:
                return dict(row)

        row = conn.execute(
            """
            SELECT chunk_id, conversation_id, start_ts, chunk_text,
                   topics, lenders, sentiment_proxy
            FROM chunks
            WHERE user_id = ?
            ORDER BY start_ts DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def load_turn_metadata(message_ids: list[str]) -> dict[str, dict]:
    if not message_ids:
        return {}
    placeholders = ",".join("?" * len(message_ids))
    sql = (
        f"SELECT message_id, user_id, conversation_id, timestamp, text, "
        f"topics, lenders, sentiment_proxy FROM user_turns "
        f"WHERE message_id IN ({placeholders})"
    )
    with db_session() as conn:
        rows = conn.execute(sql, list(message_ids)).fetchall()
    return {r["message_id"]: dict(r) for r in rows}

"""Semantic boundary chunking using cached message embeddings (no re-embed on keyword changes)."""
from __future__ import annotations

import hashlib
from datetime import datetime

import numpy as np

from src.config import (
    CHUNK_BOUNDARY_USER_ONLY,
    EXTREME_SIMILARITY_THRESHOLD,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_MESSAGES,
    SHORT_CONVERSATION_MAX_MESSAGES,
    SIMILARITY_THRESHOLD,
    TIME_GAP_HOURS,
)
from src.db import (
    db_session,
    init_chunk_messages_schema,
    init_chunks_schema,
    init_message_embeddings_schema,
    init_messages_schema,
)
from src.embeddings import cosine_similarity
from src.message_embeddings import load_or_compute_embeddings
from src.metadata import enrich_chunk, extract_user_text_from_messages, taxonomy_version


def _format_message(sender: str, text: str, timestamp: str) -> str:
    role = "user" if sender == "user" else "assistant"
    return f"[{role}] ({timestamp}) {text}"


def _chunk_id(conversation_id: str, start_idx: int) -> str:
    return hashlib.sha256(f"{conversation_id}:{start_idx}".encode()).hexdigest()[:16]


def _hours_between(ts1: str, ts2: str) -> float:
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        if "T" in ts1:
            t1 = datetime.fromisoformat(ts1.replace(" ", "T"))
            t2 = datetime.fromisoformat(ts2.replace(" ", "T"))
        else:
            t1 = datetime.strptime(ts1[:19], fmt)
            t2 = datetime.strptime(ts2[:19], fmt)
        return abs((t2 - t1).total_seconds()) / 3600
    except Exception:
        return 0.0


def _estimate_chars(messages: list[dict]) -> int:
    return sum(len(m["text"]) + 40 for m in messages)


def _build_chunk_text(messages: list[dict]) -> str:
    return "\n".join(
        _format_message(m["sender"], m["text"], m["timestamp"]) for m in messages
    )


def _should_split(
    sim: float,
    hours_gap: float,
    chunk_chars: int,
    is_short_conv: bool,
) -> bool:
    if chunk_chars >= MAX_CHUNK_CHARS:
        return True
    if hours_gap > TIME_GAP_HOURS:
        return True
    if is_short_conv:
        return sim < EXTREME_SIMILARITY_THRESHOLD
    return sim < SIMILARITY_THRESHOLD


def _boundary_similarity(
    embeddings: dict[str, np.ndarray],
    messages: list[dict],
    i: int,
    user_only: bool,
) -> float:
    """Similarity between message i-1 and i for chunk boundary."""
    m_prev, m_curr = messages[i - 1], messages[i]

    if user_only:
        if m_prev["sender"] != "user" and m_curr["sender"] != "user":
            return 1.0
        if m_prev["sender"] != "user":
            return 1.0
        if m_curr["sender"] != "user":
            return 1.0

    return cosine_similarity(
        embeddings[m_prev["message_id"]],
        embeddings[m_curr["message_id"]],
    )


def _merge_small_chunks(chunks: list[list[dict]]) -> list[list[dict]]:
    if len(chunks) <= 1:
        return chunks
    merged = [chunks[0]]
    for chunk in chunks[1:]:
        if len(chunk) < MIN_CHUNK_MESSAGES or len(merged[-1]) < MIN_CHUNK_MESSAGES:
            merged[-1] = merged[-1] + chunk
        else:
            merged.append(chunk)
    return merged


def chunk_conversation(
    messages: list[dict],
    embeddings: dict[str, np.ndarray],
) -> list[list[dict]]:
    if not messages:
        return []
    if len(messages) == 1:
        return [messages]

    is_short = len(messages) <= SHORT_CONVERSATION_MAX_MESSAGES
    raw_chunks: list[list[dict]] = []
    current = [messages[0]]

    for i in range(1, len(messages)):
        sim = _boundary_similarity(
            embeddings, messages, i, CHUNK_BOUNDARY_USER_ONLY
        )
        hours_gap = _hours_between(messages[i - 1]["timestamp"], messages[i]["timestamp"])
        chunk_chars = _estimate_chars(current)

        if _should_split(sim, hours_gap, chunk_chars, is_short):
            raw_chunks.append(current)
            current = [messages[i]]
        else:
            current.append(messages[i])

    raw_chunks.append(current)

    final: list[list[dict]] = []
    for ch in _merge_small_chunks(raw_chunks):
        if _estimate_chars(ch) <= MAX_CHUNK_CHARS:
            final.append(ch)
            continue
        start = 0
        while start < len(ch):
            part = [ch[start]]
            chars = _estimate_chars(part)
            idx = start + 1
            while idx < len(ch) and chars + len(ch[idx]["text"]) + 40 <= MAX_CHUNK_CHARS:
                part.append(ch[idx])
                chars = _estimate_chars(part)
                idx += 1
            final.append(part)
            start = idx

    return final


def run_chunking(clear: bool = True) -> dict:
    tax_ver = taxonomy_version()

    with db_session() as conn:
        init_messages_schema(conn)
        init_message_embeddings_schema(conn)
        init_chunks_schema(conn)
        init_chunk_messages_schema(conn)
        if clear:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunk_messages")

        rows = conn.execute(
            """
            SELECT message_id, user_id, conversation_id, timestamp, sender, text
            FROM messages
            ORDER BY conversation_id, timestamp
            """
        ).fetchall()

        by_conv: dict[str, list[dict]] = {}
        for row in rows:
            cid = row["conversation_id"]
            by_conv.setdefault(cid, []).append(dict(row))

        all_msgs = [dict(r) for r in rows]
        all_embeddings = load_or_compute_embeddings(all_msgs, conn, user_only=False)

        total_chunks = 0
        for conv_id, msgs in by_conv.items():
            if not msgs:
                continue
            user_id = msgs[0]["user_id"]
            chunks = chunk_conversation(msgs, all_embeddings)

            for start_idx, chunk_msgs in enumerate(chunks):
                chunk_text = _build_chunk_text(chunk_msgs)
                user_text = extract_user_text_from_messages(chunk_msgs)
                meta = enrich_chunk(chunk_text, user_text=user_text)
                cid = _chunk_id(conv_id, start_idx)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, user_id, conversation_id, start_ts, end_ts,
                     message_count, chunk_text, topics, lenders,
                     sentiment_proxy, language, indexed, taxonomy_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        cid,
                        user_id,
                        conv_id,
                        chunk_msgs[0]["timestamp"],
                        chunk_msgs[-1]["timestamp"],
                        len(chunk_msgs),
                        chunk_text,
                        meta["topics"],
                        meta["lenders"],
                        meta["sentiment_proxy"],
                        meta["language"],
                        tax_ver,
                    ),
                )
                for ord_i, m in enumerate(chunk_msgs):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO chunk_messages (chunk_id, message_id, ord)
                        VALUES (?, ?, ?)
                        """,
                        (cid, m["message_id"], ord_i),
                    )
                total_chunks += 1

    from src.embeddings import embedding_backend

    return {
        "conversations": len(by_conv),
        "chunks_created": total_chunks,
        "embedding_backend": embedding_backend(),
        "boundary_mode": "user_only" if CHUNK_BOUNDARY_USER_ONLY else "all_messages",
        "taxonomy_version": tax_ver,
    }


if __name__ == "__main__":
    print("Chunking complete:", run_chunking())

"""Persist per-message embeddings — chunk boundaries reuse cache; no re-embed on keyword changes."""
from __future__ import annotations

import sqlite3
from typing import Dict, List, Optional

import numpy as np

from src.config import EMBEDDING_VERSION
from src.db import db_session, init_message_embeddings_schema
from src.embeddings import embed_passages, embedding_backend


def _to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def embed_text_for_message(sender: str, text: str) -> str:
    """Text used for boundary detection (user-weighted option applied in chunking)."""
    return f"{sender}: {text}"


def get_cached(message_id: str, conn: sqlite3.Connection) -> Optional[np.ndarray]:
    row = conn.execute(
        "SELECT embedding FROM message_embeddings WHERE message_id = ? AND model_version = ?",
        (message_id, EMBEDDING_VERSION),
    ).fetchone()
    if row:
        return _from_blob(row["embedding"])
    return None


def load_or_compute_embeddings(
    messages: List[dict],
    conn: sqlite3.Connection,
    user_only: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Return message_id -> vector. Only calls API/local model for missing rows.
    """
    result: Dict[str, np.ndarray] = {}
    to_embed: List[dict] = []

    for m in messages:
        mid = m["message_id"]
        cached = get_cached(mid, conn)
        if cached is not None:
            result[mid] = cached
        else:
            to_embed.append(m)

    if to_embed:
        texts = []
        for m in to_embed:
            if user_only and m["sender"] != "user":
                texts.append(f"assistant: [continuation]")
            else:
                texts.append(embed_text_for_message(m["sender"], m["text"]))
        vectors = embed_passages(texts)
        for m, vec in zip(to_embed, vectors):
            mid = m["message_id"]
            result[mid] = vec
            conn.execute(
                """
                INSERT OR REPLACE INTO message_embeddings
                (message_id, model_version, embedding)
                VALUES (?, ?, ?)
                """,
                (mid, EMBEDDING_VERSION, _to_blob(vec)),
            )

    return result


def run_embed_all_messages() -> dict:
    """Batch-embed any messages missing from cache."""
    with db_session() as conn:
        init_message_embeddings_schema(conn)
        rows = conn.execute(
            "SELECT message_id, sender, text FROM messages ORDER BY conversation_id, timestamp"
        ).fetchall()
        msgs = [dict(r) for r in rows]
        before = conn.execute(
            "SELECT COUNT(*) AS c FROM message_embeddings WHERE model_version = ?",
            (EMBEDDING_VERSION,),
        ).fetchone()["c"]
        load_or_compute_embeddings(msgs, conn, user_only=False)
        after = conn.execute(
            "SELECT COUNT(*) AS c FROM message_embeddings WHERE model_version = ?",
            (EMBEDDING_VERSION,),
        ).fetchone()["c"]
    return {
        "total_messages": len(msgs),
        "cached_before": before,
        "cached_after": after,
        "newly_embedded": after - before,
        "backend": embedding_backend(),
        "model_version": EMBEDDING_VERSION,
    }


def mean_pool_chunk(message_ids: List[str], conn: sqlite3.Connection) -> np.ndarray:
    vecs = []
    for mid in message_ids:
        row = conn.execute(
            "SELECT embedding FROM message_embeddings WHERE message_id = ? AND model_version = ?",
            (mid, EMBEDDING_VERSION),
        ).fetchone()
        if row:
            vecs.append(_from_blob(row["embedding"]))
    if not vecs:
        raise ValueError("No embeddings for chunk messages")
    mean = np.mean(vecs, axis=0)
    norm = np.linalg.norm(mean) + 1e-9
    return mean / norm

"""Build user_turns SQLite rows + Chroma dense index + BM25 cache."""
from __future__ import annotations

import chromadb

import logging
import os
import time

from src.config import CHROMA_PATH, chroma_user_turn_collection_name, embedding_uses_gemini
from src.db import db_session, init_messages_schema, init_user_turns_schema
from src.metadata import enrich_chunk, taxonomy_version
from src.retrieval_v2.bm25 import build_bm25_index
from src.retrieval_v2.dense import get_user_turn_collection
from src.retrieval_v2.embeddings import embed_passages, embedding_backend

logger = logging.getLogger(__name__)


def _detect_language(text: str) -> str:
    try:
        import langdetect

        return langdetect.detect(text) if len(text) > 20 else "unknown"
    except Exception:
        return "unknown"


def build_user_turns(*, recreate_chroma: bool = True) -> dict:
    with db_session() as conn:
        init_messages_schema(conn)
        init_user_turns_schema(conn)
        conn.execute("DELETE FROM user_turns")
        rows = conn.execute(
            """
            SELECT message_id, user_id, conversation_id, timestamp, text
            FROM messages
            WHERE sender = 'user' AND text IS NOT NULL AND trim(text) != ''
            ORDER BY timestamp
            """
        ).fetchall()

    if not rows:
        return {"error": "no user messages; run ingest first"}

    inserted = 0
    texts_for_embed: list[str] = []
    ids: list[str] = []
    metadatas: list[dict] = []

    with db_session() as conn:
        for row in rows:
            text = row["text"]
            meta = enrich_chunk(text, user_text=text)
            lang = _detect_language(text)
            topics_str = meta.get("topics") or ""
            lenders_str = meta.get("lenders") or ""
            conn.execute(
                """
                INSERT INTO user_turns (
                    message_id, user_id, conversation_id, timestamp, text,
                    topics, lenders, sentiment_proxy, language, taxonomy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["message_id"],
                    row["user_id"],
                    row["conversation_id"],
                    row["timestamp"],
                    text,
                    topics_str,
                    lenders_str,
                    meta.get("sentiment_proxy", "neutral"),
                    lang,
                    taxonomy_version(),
                ),
            )
            inserted += 1
            ids.append(row["message_id"])
            texts_for_embed.append(text)
            metadatas.append(
                {
                    "user_id": row["user_id"],
                    "conversation_id": row["conversation_id"],
                    "timestamp": row["timestamp"],
                    "topics": topics_str,
                    "lenders": lenders_str,
                    "sentiment_proxy": meta.get("sentiment_proxy", "neutral"),
                    "language": lang,
                }
            )

    collection_name = chroma_user_turn_collection_name()
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if recreate_chroma:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = get_user_turn_collection(collection_name)
    logger.info(
        "Embedding %d user turns → Chroma %s (%s)",
        len(texts_for_embed),
        collection_name,
        embedding_backend(),
    )
    t0 = time.time()
    embeddings = embed_passages(texts_for_embed).tolist()
    logger.info("Embeddings done in %.1fs", time.time() - t0)

    upsert_batch = int(os.environ.get("CHROMA_UPSERT_BATCH", "32" if embedding_uses_gemini() else "64"))
    for i in range(0, len(ids), upsert_batch):
        collection.upsert(
            ids=ids[i : i + upsert_batch],
            documents=texts_for_embed[i : i + upsert_batch],
            embeddings=embeddings[i : i + upsert_batch],
            metadatas=metadatas[i : i + upsert_batch],
        )
        if i > 0 and i % (upsert_batch * 20) == 0:
            logger.info("Chroma upsert %d/%d", min(i + upsert_batch, len(ids)), len(ids))

    with db_session() as conn:
        conn.execute("UPDATE user_turns SET indexed = 1")

    bm25_stats = build_bm25_index(force=True)
    return {
        "user_turns": inserted,
        "collection": collection_name,
        "embedding_backend": embedding_backend(),
        "bm25": bm25_stats,
    }

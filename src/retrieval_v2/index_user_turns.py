"""Build user_turns SQLite rows + Chroma dense index + BM25 cache."""
from __future__ import annotations

import chromadb

from src.config import CHROMA_PATH
from src.db import db_session, init_messages_schema, init_user_turns_schema
from src.metadata import enrich_chunk, taxonomy_version
from src.retrieval_v2.bm25 import build_bm25_index
from src.retrieval_v2.dense import USER_TURN_COLLECTION, get_user_turn_collection
from src.retrieval_v2.embeddings import embed_passages, embedding_backend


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

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if recreate_chroma:
        try:
            client.delete_collection(USER_TURN_COLLECTION)
        except Exception:
            pass

    collection = get_user_turn_collection()
    embeddings = embed_passages(texts_for_embed).tolist()
    batch = 64
    for i in range(0, len(ids), batch):
        collection.upsert(
            ids=ids[i : i + batch],
            documents=texts_for_embed[i : i + batch],
            embeddings=embeddings[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )

    with db_session() as conn:
        conn.execute("UPDATE user_turns SET indexed = 1")

    bm25_stats = build_bm25_index(force=True)
    return {
        "user_turns": inserted,
        "collection": USER_TURN_COLLECTION,
        "embedding_backend": embedding_backend(),
        "bm25": bm25_stats,
    }

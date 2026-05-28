#!/usr/bin/env python3
"""
Re-apply topic/lender/sentiment tags from config/topics.yaml + E5 prototypes.
Does NOT re-embed chunks or re-chunk. Updates SQLite + Chroma metadata only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import USE_TOPIC_EMBEDDINGS
from src.db import db_session
from src.indexing import COLLECTION_NAME, get_chroma_collection
from src.metadata import (
    detect_lenders,
    detect_sentiment,
    detect_topics_regex,
    enrich_chunk,
    extract_user_text,
    load_taxonomy,
    taxonomy_version,
)
from src.topic_classifier import detect_topics_embedding_batch, load_topic_prototypes

CRISIS_KEYWORDS = [
    "ज़िंदगी बहुत कीमती",
    "helpline",
    "iCall",
    "Vandrevala",
    "गलत कदम",
    "suicide",
    "self harm",
    "मन में ला रहे",
    "घर आने की धमकी",
    "jaan de dunga",
    "kuch kar lunga",
]


def _ensure_sensitive_column(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    if "sensitive_content" not in cols:
        conn.execute(
            "ALTER TABLE chunks ADD COLUMN sensitive_content INTEGER NOT NULL DEFAULT 0"
        )


def _is_sensitive(chunk_text: str) -> bool:
    low = (chunk_text or "").lower()
    for kw in CRISIS_KEYWORDS:
        if kw.lower() in low or kw in chunk_text:
            return True
    return False


def main():
    load_taxonomy()
    if USE_TOPIC_EMBEDDINGS:
        load_topic_prototypes()
    ver = taxonomy_version()
    updated = 0
    sensitive_flagged = 0

    with db_session() as conn:
        _ensure_sensitive_column(conn)
        rows = conn.execute(
            "SELECT chunk_id, chunk_text FROM chunks"
        ).fetchall()

        user_texts = [extract_user_text(r["chunk_text"]) for r in rows]
        emb_topics_batch: list[list[str]] = []
        if USE_TOPIC_EMBEDDINGS:
            print(f"Embedding topic labels for {len(rows)} chunks...")
            emb_topics_batch = detect_topics_embedding_batch(user_texts)

        for i, row in enumerate(rows):
            chunk_text = row["chunk_text"]
            user_text = user_texts[i]
            regex_topics = set(detect_topics_regex(user_text))
            emb_topics = set(emb_topics_batch[i]) if emb_topics_batch else set()
            topics = ",".join(sorted(regex_topics | emb_topics))

            lenders_list = detect_lenders(user_text)
            sensitive = 1 if _is_sensitive(chunk_text) else 0
            if sensitive:
                sensitive_flagged += 1
            meta = {
                "topics": topics,
                "lenders": ",".join(lenders_list) if lenders_list else "",
                "sentiment_proxy": detect_sentiment(user_text),
                "language": enrich_chunk(chunk_text, user_text=user_text)["language"],
            }
            conn.execute(
                """
                UPDATE chunks SET topics = ?, lenders = ?, sentiment_proxy = ?,
                language = ?, taxonomy_version = ?, indexed = 0, sensitive_content = ?
                WHERE chunk_id = ?
                """,
                (
                    meta["topics"],
                    meta["lenders"],
                    meta["sentiment_proxy"],
                    meta["language"],
                    ver,
                    sensitive,
                    row["chunk_id"],
                ),
            )
            updated += 1

    collection = get_chroma_collection()
    with db_session() as conn:
        rows = conn.execute(
            "SELECT chunk_id, user_id, conversation_id, start_ts, topics, lenders, "
            "sentiment_proxy, language FROM chunks"
        ).fetchall()

    batch_ids, batch_meta = [], []
    for row in rows:
        batch_ids.append(row["chunk_id"])
        batch_meta.append(
            {
                "user_id": row["user_id"],
                "conversation_id": row["conversation_id"],
                "start_ts": row["start_ts"],
                "topics": row["topics"] or "",
                "lenders": row["lenders"] or "",
                "sentiment_proxy": row["sentiment_proxy"],
                "language": row["language"],
            }
        )

    if batch_ids:
        collection.update(ids=batch_ids, metadatas=batch_meta)

    with db_session() as conn:
        conn.execute("UPDATE chunks SET indexed = 1")

    print(
        {
            "chunks_metadata_updated": updated,
            "sensitive_content_flagged": sensitive_flagged,
            "taxonomy_version": ver,
            "topic_embeddings": USE_TOPIC_EMBEDDINGS,
            "chroma_collection": COLLECTION_NAME,
            "note": "Chunk vectors unchanged; topics = regex ∪ E5 prototypes",
        }
    )


if __name__ == "__main__":
    main()

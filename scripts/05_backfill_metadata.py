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


def main():
    load_taxonomy()
    if USE_TOPIC_EMBEDDINGS:
        load_topic_prototypes()
    ver = taxonomy_version()
    updated = 0

    with db_session() as conn:
        rows = conn.execute(
            "SELECT chunk_id, chunk_text FROM chunks"
        ).fetchall()

        user_texts = [extract_user_text(r["chunk_text"]) for r in rows]
        emb_topics_batch: list[list[str]] = []
        if USE_TOPIC_EMBEDDINGS:
            print(f"Embedding topic labels for {len(rows)} chunks...")
            emb_topics_batch = detect_topics_embedding_batch(user_texts)

        for i, row in enumerate(rows):
            user_text = user_texts[i]
            regex_topics = set(detect_topics_regex(user_text))
            emb_topics = set(emb_topics_batch[i]) if emb_topics_batch else set()
            topics = ",".join(sorted(regex_topics | emb_topics))

            lenders_list = detect_lenders(user_text)
            meta = {
                "topics": topics,
                "lenders": ",".join(lenders_list) if lenders_list else "",
                "sentiment_proxy": detect_sentiment(user_text),
                "language": enrich_chunk(row["chunk_text"], user_text=user_text)["language"],
            }
            conn.execute(
                """
                UPDATE chunks SET topics = ?, lenders = ?, sentiment_proxy = ?,
                language = ?, taxonomy_version = ?, indexed = 0
                WHERE chunk_id = ?
                """,
                (
                    meta["topics"],
                    meta["lenders"],
                    meta["sentiment_proxy"],
                    meta["language"],
                    ver,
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
            "taxonomy_version": ver,
            "topic_embeddings": USE_TOPIC_EMBEDDINGS,
            "chroma_collection": COLLECTION_NAME,
            "note": "Chunk vectors unchanged; topics = regex ∪ E5 prototypes",
        }
    )


if __name__ == "__main__":
    main()

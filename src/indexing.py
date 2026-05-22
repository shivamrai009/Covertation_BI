"""Index chunks into Chroma using mean-pooled message embeddings."""
from __future__ import annotations

import chromadb

from src.config import CHROMA_PATH, DB_PATH
from src.db import db_session, init_chunk_messages_schema
from src.embeddings import embed_passages, embedding_backend
from src.message_embeddings import mean_pool_chunk

COLLECTION_NAME = "conversation_chunks"


def get_chroma_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_message_ids(conn, chunk_id: str) -> list[str]:
    rows = conn.execute(
        "SELECT message_id FROM chunk_messages WHERE chunk_id = ? ORDER BY ord",
        (chunk_id,),
    ).fetchall()
    return [r["message_id"] for r in rows]


def _build_embeddings(conn, rows) -> list:
    vectors = []
    for row in rows:
        mids = _chunk_message_ids(conn, row["chunk_id"])
        if not mids:
            raise ValueError("missing chunk_messages")
        vectors.append(mean_pool_chunk(mids, conn).tolist())
    return vectors


def run_indexing(recreate: bool = True) -> dict:
    with db_session() as conn:
        init_chunk_messages_schema(conn)
        rows = conn.execute(
            "SELECT chunk_id, user_id, conversation_id, start_ts, chunk_text, "
            "topics, lenders, sentiment_proxy, language FROM chunks"
        ).fetchall()

    if not rows:
        return {"indexed": 0, "error": "no chunks found; run chunking first"}

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if recreate:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids, documents, metadatas = [], [], []
    for row in rows:
        ids.append(row["chunk_id"])
        documents.append(row["chunk_text"])
        metadatas.append(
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

    vector_mode = "mean_pool_message_embeddings"
    with db_session() as conn:
        try:
            all_embeddings = _build_embeddings(conn, rows)
        except Exception:
            all_embeddings = embed_passages([r["chunk_text"] for r in rows]).tolist()
            vector_mode = "embed_chunk_text_fallback"

    batch_size = 64
    for i in range(0, len(documents), batch_size):
        try:
            collection.add(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                embeddings=all_embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )
        except Exception:
            # Collection may exist from partial run — upsert batch
            collection.upsert(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                embeddings=all_embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

    with db_session() as conn:
        conn.execute("UPDATE chunks SET indexed = 1")

    return {
        "indexed": len(ids),
        "collection": COLLECTION_NAME,
        "db": str(DB_PATH),
        "embedding_backend": embedding_backend(),
        "chunk_vectors": vector_mode,
    }


if __name__ == "__main__":
    print("Indexing complete:", run_indexing())

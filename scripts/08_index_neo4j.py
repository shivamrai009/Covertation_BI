#!/usr/bin/env python3
"""One-time ingest: SQLite user_turns → Gemini embeddings → Neo4j vector index."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


from src.neo4j_retriever import (
    VECTOR_DIM,
    embed_documents,
    get_driver,
    get_gemini_client,
    neo4j_session,
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DB_PATH = os.getenv("CHUNKS_DB", str(ROOT / "chunks.db"))
BATCH_SIZE = int(os.getenv("NEO4J_INDEX_BATCH_SIZE", "50"))

TURNS_SQL = """
SELECT
    ut.message_id AS turn_id,
    ut.user_id,
    ut.text,
    ut.timestamp,
    ut.lenders AS lender,
    cs.credit_score,
    cs.risk_level
FROM user_turns ut
LEFT JOIN (
    SELECT
        user_id,
        MAX(score) AS credit_score,
        CASE WHEN MAX(score) < 600 THEN 'high' ELSE 'low' END AS risk_level
    FROM fact_credit_scores
    GROUP BY user_id
) cs ON ut.user_id = cs.user_id
ORDER BY ut.message_id
"""


def create_schema(session) -> None:
    """Create Neo4j constraints and vector index."""
    session.run("CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE")
    session.run("CREATE CONSTRAINT turn_id IF NOT EXISTS FOR (t:Turn) REQUIRE t.turn_id IS UNIQUE")
    session.run(
        f"""
        CREATE VECTOR INDEX turn_embeddings IF NOT EXISTS
        FOR (t:Turn) ON (t.embedding)
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {VECTOR_DIM},
                `vector.similarity_function`: 'cosine'
            }}
        }}
        """
    )
    print("Schema and vector index created.")


def _primary_lender(raw) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s == "[]":
        return None
    return s.split(",")[0].strip() or None


def _write_batch(tx, batch: list[sqlite3.Row], embeddings: list[list[float]]) -> None:
    for row, emb in zip(batch, embeddings):
        lender = _primary_lender(row["lender"])
        tx.run(
            """
            MERGE (u:User {user_id: $user_id})
            SET u.credit_score = $credit_score,
                u.risk_level   = $risk_level
            WITH u
            WHERE $lender IS NOT NULL
            SET u.lender = $lender
            """,
            user_id=row["user_id"],
            credit_score=row["credit_score"],
            risk_level=row["risk_level"],
            lender=lender,
        )
        tx.run(
            """
            MERGE (t:Turn {turn_id: $turn_id})
            SET t.text      = $text,
                t.timestamp = $timestamp,
                t.embedding = $embedding
            WITH t
            MATCH (u:User {user_id: $user_id})
            MERGE (u)-[:HAS_TURN]->(t)
            """,
            turn_id=row["turn_id"],
            text=row["text"],
            timestamp=str(row["timestamp"]),
            embedding=emb,
            user_id=row["user_id"],
        )


def ingest_turns(session, db_path: str, gemini_client, backend: str) -> None:
    """Read user_turns from SQLite, embed, write to Neo4j."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(TURNS_SQL).fetchall()
    except sqlite3.OperationalError as exc:
        conn.close()
        raise SystemExit(
            f"SQLite error ({exc}). Run scripts/06_build_user_turns.py first."
        ) from exc
    conn.close()

    if not rows:
        print("No user_turns rows found — nothing to index.")
        return

    print(f"Indexing {len(rows)} user turns into Neo4j from {db_path}...")

    def write_batch(tx, batch_rows, batch_embs):
        _write_batch(tx, batch_rows, batch_embs)

    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        texts = [r["text"] for r in batch]
        embeddings = embed_documents(texts, gemini_client, backend)
        if len(embeddings) != len(batch):
            raise RuntimeError(f"Embedding count mismatch: {len(embeddings)} != {len(batch)}")
        session.execute_write(write_batch, batch, embeddings)
        print(f"  Indexed {min(i + BATCH_SIZE, len(rows))}/{len(rows)} turns...")

    print("Done. Neo4j index built.")


def main() -> None:
    from src.neo4j_retriever import neo4j_config

    if not neo4j_config()["password"]:
        raise SystemExit("NEO4J_PASSWORD is required (set in .env)")

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for Neo4j indexing")

    gemini_client, backend = get_gemini_client()
    if not gemini_client or backend == "none":
        raise RuntimeError("Install google-genai and set GEMINI_API_KEY for embeddings")

    print(f"Embedding model: {os.getenv('GEMINI_EMBEDDING_MODEL', 'gemini-embedding-001')} ({VECTOR_DIM}-d)")
    driver = get_driver()
    try:
        with neo4j_session(driver) as session:
            create_schema(session)
            ingest_turns(session, DB_PATH, gemini_client, backend)
    finally:
        driver.close()


if __name__ == "__main__":
    main()

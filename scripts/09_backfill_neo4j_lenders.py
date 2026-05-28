#!/usr/bin/env python3
"""Backfill User.lender in Neo4j from SQLite user_turns (primary lender = first in CSV)."""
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

from src.neo4j_retriever import get_driver, neo4j_config, neo4j_session

DB_PATH = os.getenv("CHUNKS_DB", str(ROOT / "chunks.db"))
BATCH_SIZE = int(os.getenv("NEO4J_LENDER_BATCH_SIZE", "200"))

LENDERS_SQL = """
SELECT user_id, MIN(lenders) AS lenders
FROM user_turns
WHERE lenders IS NOT NULL
  AND TRIM(lenders) != ''
  AND TRIM(lenders) != '[]'
GROUP BY user_id
"""


def primary_lender(raw: str | None) -> str:
    if not raw:
        return ""
    return str(raw).strip().split(",")[0].strip()


def load_user_lenders(db_path: str) -> dict[str, str]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(LENDERS_SQL).fetchall()
    except sqlite3.OperationalError as exc:
        raise SystemExit(
            f"SQLite error ({exc}). Run scripts/06_build_user_turns.py first."
        ) from exc
    finally:
        conn.close()

    out: dict[str, str] = {}
    for row in rows:
        lender = primary_lender(row["lenders"])
        if lender:
            out[row["user_id"]] = lender
    return out


def backfill(session, user_lender: dict[str, str]) -> int:
    items = list(user_lender.items())
    updated = 0
    for i in range(0, len(items), BATCH_SIZE):
        batch = [
            {"user_id": uid, "lender": lender}
            for uid, lender in items[i : i + BATCH_SIZE]
        ]
        session.run(
            """
            UNWIND $batch AS row
            MATCH (u:User {user_id: row.user_id})
            SET u.lender = row.lender
            """,
            batch=batch,
        )
        updated += len(batch)
        print(f"  Updated {min(updated, len(items))}/{len(items)} users...")
    return updated


def verify(session) -> None:
    n = session.run(
        "MATCH (u:User) WHERE u.lender IS NOT NULL AND u.lender <> '' RETURN count(u) AS n"
    ).single()["n"]
    sample = session.run(
        "MATCH (u:User) WHERE u.lender IS NOT NULL AND u.lender <> '' "
        "RETURN u.lender AS lender LIMIT 8"
    ).data()
    print(f"Users with lender in Neo4j: {n}")
    print(f"Sample lenders: {[r['lender'] for r in sample]}")


def main() -> None:
    cfg = neo4j_config()
    if not cfg["password"]:
        raise SystemExit("NEO4J_PASSWORD is required (set in .env)")

    user_lender = load_user_lenders(DB_PATH)
    print(f"Users with lender data in SQLite: {len(user_lender)}")
    if not user_lender:
        print("Nothing to backfill.")
        return

    print(f"Neo4j user={cfg['user']!r} database={cfg['database']!r}")
    driver = get_driver()
    try:
        with neo4j_session(driver) as session:
            backfill(session, user_lender)
            verify(session)
    finally:
        driver.close()
    print("Done.")


if __name__ == "__main__":
    main()

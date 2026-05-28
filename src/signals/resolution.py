"""Resolution signal — assistant closed the issue in chunk."""
from __future__ import annotations

import re
import sqlite3

from src.config import DB_PATH

_RESOLVED_EN = (
    "resolved",
    "sorted",
    "done",
    "closed",
    "fixed",
    "completed",
)
_RESOLVED_HI = (
    "ho gaya",
    "kar diya",
    "theek ho",
    "solve",
    "done kar",
)
_RESOLVED_TE = (
    "పరిష్కరించ",
    "పూర్తయింది",
)
_ALL_MARKERS = _RESOLVED_EN + _RESOLVED_HI + _RESOLVED_TE


def _last_assistant_text(chunk_text: str) -> str:
    last = ""
    try:
        for line in (chunk_text or "").split("\n"):
            if line.startswith("[assistant]"):
                last = line.split(")", 1)[-1].strip() if ")" in line else line[11:].strip()
    except Exception:
        return ""
    return last


def extract_resolution(chunk_text: str) -> bool:
    """True if the last assistant line in the chunk signals resolution."""
    try:
        text = _last_assistant_text(chunk_text).lower()
        if not text:
            return False
        return any(m in text for m in _ALL_MARKERS)
    except Exception:
        return False


def init_fact_resolution_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fact_resolution (
            chunk_id TEXT PRIMARY KEY,
            resolved INTEGER NOT NULL,
            user_id TEXT NOT NULL
        )
        """
    )


def build_fact_resolution(db_path: str | None = None) -> int:
    """Scan chunks and upsert fact_resolution. Returns rows written."""
    path = db_path or str(DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        init_fact_resolution_schema(conn)
        rows = conn.execute(
            "SELECT chunk_id, chunk_text, user_id FROM chunks"
        ).fetchall()
        n = 0
        for row in rows:
            try:
                resolved = extract_resolution(row["chunk_text"] or "")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fact_resolution (chunk_id, resolved, user_id)
                    VALUES (?, ?, ?)
                    """,
                    (row["chunk_id"], 1 if resolved else 0, row["user_id"]),
                )
                n += 1
            except Exception:
                continue
        conn.commit()
        return n
    finally:
        conn.close()

"""Ingest conversations.json into SQLite messages table."""
import hashlib
import json
from datetime import datetime

from src.config import CONVERSATIONS_JSON
from src.db import db_session, init_messages_schema

NOISE_TEXTS = frozenset({"generate_summary", ""})


def _message_id(conversation_id: str, idx: int, text: str) -> str:
    raw = f"{conversation_id}:{idx}:{text[:64]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _parse_timestamp(ts: str) -> str:
    """Normalize to ISO format for filtering."""
    try:
        dt = datetime.strptime(ts.strip(), "%Y-%m-%d %H:%M:%S")
        return dt.isoformat(sep=" ")
    except ValueError:
        return ts


def load_conversations() -> list[dict]:
    with open(CONVERSATIONS_JSON, encoding="utf-8") as f:
        return json.load(f)


def ingest(clear: bool = True) -> dict:
    conversations = load_conversations()
    inserted = 0
    skipped = 0

    with db_session() as conn:
        init_messages_schema(conn)
        if clear:
            conn.execute("DELETE FROM messages")

        for conv in conversations:
            user_id = conv["user_id"]
            conversation_id = conv["conversation_id"]
            for idx, msg in enumerate(conv.get("messages", [])):
                text = (msg.get("text") or "").strip()
                if text in NOISE_TEXTS:
                    skipped += 1
                    continue
                sender = msg.get("sender", "unknown")
                timestamp = _parse_timestamp(msg.get("timestamp", ""))
                message_id = _message_id(conversation_id, idx, text)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO messages
                    (message_id, user_id, conversation_id, timestamp, sender, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (message_id, user_id, conversation_id, timestamp, sender, text),
                )
                inserted += 1

    return {
        "conversations": len(conversations),
        "messages_inserted": inserted,
        "messages_skipped": skipped,
    }


if __name__ == "__main__":
    stats = ingest()
    print("Ingest complete:", stats)

"""SQLite helpers."""
import sqlite3
from contextlib import contextmanager

from src.config import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_messages_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS messages (
            message_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            sender TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
        CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id);
        """
    )


def init_message_embeddings_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS message_embeddings (
            message_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            embedding BLOB NOT NULL,
            PRIMARY KEY (message_id, model_version)
        );
        """
    )


def init_chunk_messages_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunk_messages (
            chunk_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            ord INTEGER NOT NULL,
            PRIMARY KEY (chunk_id, message_id)
        );
        CREATE INDEX IF NOT EXISTS idx_chunk_messages_chunk ON chunk_messages(chunk_id);
        """
    )


def _migrate_chunks(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    if cols and "taxonomy_version" not in cols:
        conn.execute(
            "ALTER TABLE chunks ADD COLUMN taxonomy_version INTEGER NOT NULL DEFAULT 0"
        )
    if cols and "sensitive_content" not in cols:
        conn.execute(
            "ALTER TABLE chunks ADD COLUMN sensitive_content INTEGER NOT NULL DEFAULT 0"
        )


def init_chunks_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            start_ts TEXT NOT NULL,
            end_ts TEXT NOT NULL,
            message_count INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            topics TEXT NOT NULL DEFAULT '',
            lenders TEXT NOT NULL DEFAULT '',
            sentiment_proxy TEXT NOT NULL DEFAULT 'neutral',
            language TEXT NOT NULL DEFAULT 'unknown',
            indexed INTEGER NOT NULL DEFAULT 0,
            taxonomy_version INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks(user_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_conv ON chunks(conversation_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_topics ON chunks(topics);
        """
    )
    _migrate_chunks(conn)


def init_behavioral_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS behavioral_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            event_type TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_be_user ON behavioral_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_be_type ON behavioral_events(event_type);

        CREATE TABLE IF NOT EXISTS conversation_metrics (
            user_id TEXT PRIMARY KEY,
            reopen_count INTEGER NOT NULL DEFAULT 0,
            escalation_count INTEGER NOT NULL DEFAULT 0,
            settlement_mentions INTEGER NOT NULL DEFAULT 0,
            emi_failure_count INTEGER NOT NULL DEFAULT 0,
            lenders TEXT NOT NULL DEFAULT '',
            topics TEXT NOT NULL DEFAULT '',
            last_active TEXT NOT NULL DEFAULT '',
            avg_sentiment TEXT NOT NULL DEFAULT 'neutral'
        );
        """
    )


def init_fact_credit_scores_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS fact_credit_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            score INTEGER NOT NULL,
            old_score INTEGER,
            confidence REAL NOT NULL DEFAULT 0.9,
            snippet TEXT NOT NULL DEFAULT '',
            UNIQUE(message_id, score)
        );
        CREATE INDEX IF NOT EXISTS idx_fcs_user ON fact_credit_scores(user_id);
        CREATE INDEX IF NOT EXISTS idx_fcs_score ON fact_credit_scores(score);
        CREATE INDEX IF NOT EXISTS idx_fcs_ts ON fact_credit_scores(ts);
        """
    )


def init_user_turns_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS user_turns (
            message_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            text TEXT NOT NULL,
            topics TEXT NOT NULL DEFAULT '',
            lenders TEXT NOT NULL DEFAULT '',
            sentiment_proxy TEXT NOT NULL DEFAULT 'neutral',
            language TEXT NOT NULL DEFAULT 'unknown',
            indexed INTEGER NOT NULL DEFAULT 0,
            taxonomy_version INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_user_turns_user ON user_turns(user_id);
        CREATE INDEX IF NOT EXISTS idx_user_turns_ts ON user_turns(timestamp);
        CREATE INDEX IF NOT EXISTS idx_user_turns_topics ON user_turns(topics);
        """
    )

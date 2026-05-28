#!/usr/bin/env python3
"""Extract structured signals via src/signals/registry."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.db import db_session, init_behavioral_schema, init_fact_credit_scores_schema
from src.signals.registry import CHUNK_SIGNALS, REGISTRY


def _persist(conn, fact) -> None:
    if fact.table == "fact_credit_scores":
        conn.execute(
            """
            INSERT OR IGNORE INTO fact_credit_scores
            (user_id, conversation_id, message_id, ts, score, old_score, confidence, snippet)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fact.user_id,
                fact.conversation_id,
                fact.message_id,
                fact.ts,
                fact.fields["score"],
                fact.fields.get("old_score"),
                fact.fields["confidence"],
                fact.fields["snippet"],
            ),
        )
    elif fact.table == "behavioral_events":
        conn.execute(
            """
            INSERT INTO behavioral_events
            (user_id, conversation_id, message_id, ts, event_type, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                fact.user_id,
                fact.conversation_id,
                fact.message_id,
                fact.ts,
                fact.fields["event_type"],
                fact.fields["metadata_json"],
            ),
        )


def _build_metrics(conn) -> None:
    conn.execute("DELETE FROM conversation_metrics")
    conn.execute(
        """
        INSERT INTO conversation_metrics
        (user_id, reopen_count, escalation_count, settlement_mentions, emi_failure_count,
         lenders, topics, last_active, avg_sentiment)
        SELECT m.user_id,
            SUM(CASE WHEN e.event_type='reopen' THEN 1 ELSE 0 END),
            SUM(CASE WHEN e.event_type='escalation' THEN 1 ELSE 0 END),
            SUM(CASE WHEN e.event_type='settlement_mention' THEN 1 ELSE 0 END),
            SUM(CASE WHEN e.event_type='emi_failure' THEN 1 ELSE 0 END),
            COALESCE((SELECT lenders FROM chunks c WHERE c.user_id=m.user_id LIMIT 1), ''),
            COALESCE((SELECT topics FROM chunks c WHERE c.user_id=m.user_id LIMIT 1), ''),
            MAX(m.timestamp),
            'neutral'
        FROM messages m
        LEFT JOIN behavioral_events e ON e.user_id=m.user_id
        WHERE m.sender='user'
        GROUP BY m.user_id
        """
    )


def _run_message_signals(conn) -> int:
    conn.execute("DELETE FROM fact_credit_scores")
    conn.execute("DELETE FROM behavioral_events")
    rows = conn.execute(
        "SELECT message_id, user_id, conversation_id, timestamp, text FROM messages WHERE sender='user'"
    ).fetchall()
    n = 0
    for row in rows:
        for ext in REGISTRY:
            for fact in ext.extract(
                row["message_id"],
                row["user_id"],
                row["conversation_id"],
                row["timestamp"],
                row["text"],
            ):
                _persist(conn, fact)
                n += 1
    _build_metrics(conn)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured signals")
    parser.add_argument(
        "--signal",
        choices=["all", "resolution", "credit_score", "behavioral"],
        default="all",
        help="Which extractor to run (default: all message signals + optional chunk signals)",
    )
    args = parser.parse_args()

    if args.signal == "resolution":
        n = CHUNK_SIGNALS["resolution"]()
        print(f"fact_resolution: {n} chunks")
        return

    with db_session() as conn:
        init_fact_credit_scores_schema(conn)
        init_behavioral_schema(conn)

        if args.signal == "all":
            n = _run_message_signals(conn)
            res_n = CHUNK_SIGNALS["resolution"]()
            cs = conn.execute("SELECT COUNT(*) FROM fact_credit_scores").fetchone()[0]
            be = conn.execute("SELECT COUNT(*) FROM behavioral_events").fetchone()[0]
            cm = conn.execute("SELECT COUNT(*) FROM conversation_metrics").fetchone()[0]
            fr = conn.execute("SELECT COUNT(*) FROM fact_resolution").fetchone()[0]
            print(
                f"Facts: {n} rows | credit_scores={cs} behavioral_events={be} "
                f"users_metrics={cm} fact_resolution={fr} (chunks={res_n})"
            )
            return

        registry = [e for e in REGISTRY if e.name == args.signal]
        if not registry:
            print(f"Unknown message signal: {args.signal}")
            sys.exit(1)
        if args.signal == "credit_score":
            conn.execute("DELETE FROM fact_credit_scores")
        elif args.signal == "behavioral":
            conn.execute("DELETE FROM behavioral_events")
        n = 0
        rows = conn.execute(
            "SELECT message_id, user_id, conversation_id, timestamp, text FROM messages WHERE sender='user'"
        ).fetchall()
        for row in rows:
            for ext in registry:
                for fact in ext.extract(
                    row["message_id"],
                    row["user_id"],
                    row["conversation_id"],
                    row["timestamp"],
                    row["text"],
                ):
                    _persist(conn, fact)
                    n += 1
        if args.signal == "behavioral":
            _build_metrics(conn)
        print(f"{args.signal}: {n} facts written")


if __name__ == "__main__":
    main()

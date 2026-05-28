"""SQLite cohort narrowing by topic / user."""
from __future__ import annotations

from typing import Iterable

from src.db import db_session


def allowed_user_ids_for_topics(topics: Iterable[str] | None) -> set[str] | None:
    """
    Users with at least one turn tagged with any requested topic.
    Returns None if no topic filter.
    """
    topic_list = [str(t).strip() for t in (topics or []) if str(t).strip()]
    if not topic_list:
        return None

    allowed: set[str] = set()
    with db_session() as conn:
        for topic in topic_list:
            pattern = f"%{topic}%"
            for row in conn.execute(
                """
                SELECT DISTINCT user_id FROM user_turns
                WHERE TRIM(topics) != '' AND TRIM(topics) != '[]'
                  AND (topics = ? OR topics LIKE ? OR topics LIKE ? OR topics LIKE ?)
                """,
                (topic, pattern, f"{topic},%", f"%,{topic},%"),
            ).fetchall():
                allowed.add(row["user_id"])
            for row in conn.execute(
                """
                SELECT DISTINCT user_id FROM chunks
                WHERE TRIM(topics) != '' AND TRIM(topics) != '[]'
                  AND (topics = ? OR topics LIKE ? OR topics LIKE ? OR topics LIKE ?)
                """,
                (topic, pattern, f"{topic},%", f"%,{topic},%"),
            ).fetchall():
                allowed.add(row["user_id"])
    return allowed


def message_ids_for_users(user_ids: set[str] | None) -> set[str] | None:
    if user_ids is None:
        return None
    if not user_ids:
        return set()
    placeholders = ",".join("?" * len(user_ids))
    with db_session() as conn:
        rows = conn.execute(
            f"SELECT message_id FROM user_turns WHERE user_id IN ({placeholders})",
            list(user_ids),
        ).fetchall()
    return {r["message_id"] for r in rows}


def allowed_user_ids_for_product(
    product_id: str | None,
    *,
    within_user_ids: set[str] | None = None,
) -> set[str] | None:
    """
    Users whose messages / turns / chunks mention product phrases
    (home loan, mortgage, etc.). Optional within_user_ids narrows search.
    """
    if not product_id:
        return None

    from src.retrieval_core.synonym_expansion import phrases_for_product

    phrases = [p for p in phrases_for_product(product_id) if len(str(p).strip()) >= 3]
    if not phrases:
        return None

    allowed: set[str] = set()
    uid_filter_sql = ""
    uid_params: list = []
    if within_user_ids is not None:
        if not within_user_ids:
            return set()
        placeholders = ",".join("?" * len(within_user_ids))
        uid_filter_sql = f" AND user_id IN ({placeholders})"
        uid_params = list(within_user_ids)

    with db_session() as conn:
        for phrase in phrases[:12]:
            pattern = f"%{phrase}%"
            params = [pattern, *uid_params]
            for row in conn.execute(
                f"""
                SELECT DISTINCT user_id FROM messages
                WHERE TRIM(COALESCE(text, '')) != ''
                  AND LOWER(text) LIKE LOWER(?)
                {uid_filter_sql}
                """,
                params,
            ).fetchall():
                allowed.add(row["user_id"])
            for row in conn.execute(
                f"""
                SELECT DISTINCT user_id FROM user_turns
                WHERE TRIM(COALESCE(text, '')) != ''
                  AND LOWER(text) LIKE LOWER(?)
                {uid_filter_sql}
                """,
                params,
            ).fetchall():
                allowed.add(row["user_id"])
            for row in conn.execute(
                f"""
                SELECT DISTINCT user_id FROM chunks
                WHERE TRIM(COALESCE(chunk_text, '')) != ''
                  AND LOWER(chunk_text) LIKE LOWER(?)
                {uid_filter_sql}
                """,
                params,
            ).fetchall():
                allowed.add(row["user_id"])
    return allowed


def cohort_user_ids_lender_and_product(
    *,
    lender_user_ids: set[str] | None,
    product_id: str,
    topic_keys: list[str] | None = None,
) -> tuple[set[str], dict[str, int]]:
    """
    Users matching lender AND (topic metadata tags OR product phrases in text).
    Covers HDFC+home_loan where tags exist without literal 'home loan' in snippet.
    """
    if lender_user_ids is None:
        return set(), {}
    if not lender_user_ids:
        return set(), {}

    combined: set[str] = set()
    stats: dict[str, int] = {}
    if topic_keys:
        topic_uids = allowed_user_ids_for_topics(topic_keys) or set()
        tagged = topic_uids & lender_user_ids
        combined |= tagged
        stats["topic_tagged_in_lender"] = len(tagged)

    text_uids = (
        allowed_user_ids_for_product(product_id, within_user_ids=lender_user_ids) or set()
    )
    combined |= text_uids
    stats["product_text_in_lender"] = len(text_uids)
    stats["combined"] = len(combined)
    return combined, stats


def intersect_user_sets(*sets: set[str] | None) -> set[str] | None:
    """Intersect cohorts; None means unconstrained."""
    active = [s for s in sets if s is not None]
    if not active:
        return None
    out = set(active[0])
    for s in active[1:]:
        out &= s
    return out

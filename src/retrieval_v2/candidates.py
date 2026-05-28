"""Metadata narrowing on user_turns table."""
from __future__ import annotations

from src.db import db_session
from src.plan_types import QueryPlan
from src.retrieval_v2.contamination import user_turn_matches_topics
from src.sql_builder import build_sql_where


def _where_user_turns(plan: QueryPlan, *, include_dates: bool = True) -> tuple[str, list]:
    filters = dict(plan.filters or {})
    tr = dict(plan.time_range or {}) if include_dates else {}
    shadow = QueryPlan(
        semantic_query=plan.semantic_query,
        filters=filters,
        time_range=tr,
        top_k=plan.top_k,
        intent=plan.intent,
        planner_backend=plan.planner_backend,
        qualifiers=list(plan.qualifiers or []),
        must_cooccur=plan.must_cooccur,
        exclude_topics=list(getattr(plan, "exclude_topics", None) or []),
        exclude_lenders=list(getattr(plan, "exclude_lenders", None) or []),
    )
    where, params, _ = build_sql_where(shadow, table="user_turns")
    return where, params


def narrow_user_ids(plan: QueryPlan, *, include_dates: bool = True) -> set[str] | None:
    filters = plan.filters or {}
    topics = filters.get("topics") or []
    lenders = filters.get("lenders") or []
    sentiment = filters.get("sentiment_proxy")
    tr = plan.time_range or {} if include_dates else {}
    if not topics and not lenders and not sentiment and not tr.get("start"):
        return None

    where, params = _where_user_turns(plan, include_dates=include_dates)
    sql = f"SELECT DISTINCT user_id FROM user_turns WHERE {where}"

    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {r["user_id"] for r in rows}


def narrow_message_ids(plan: QueryPlan, *, include_dates: bool = True) -> set[str] | None:
    filters = plan.filters or {}
    topics = filters.get("topics") or []
    lenders = filters.get("lenders") or []
    sentiment = filters.get("sentiment_proxy")
    tr = plan.time_range or {} if include_dates else {}
    if not topics and not lenders and not sentiment and not tr.get("start"):
        return None

    where, params = _where_user_turns(plan, include_dates=include_dates)
    sql = f"SELECT message_id FROM user_turns WHERE {where}"

    filter_topics = (plan.filters or {}).get("topics")
    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = {r["message_id"] for r in rows}
    if not filter_topics:
        return out
    if not out:
        return set()
    placeholders = ",".join("?" * len(out))
    with db_session() as conn:
        texts = conn.execute(
            f"SELECT message_id, text FROM user_turns WHERE message_id IN ({placeholders})",
            list(out),
        ).fetchall()
    return {
        r["message_id"]
        for r in texts
        if user_turn_matches_topics(r["text"], filter_topics)
    }


def resolve_candidates(
    plan: QueryPlan, *, allow_relaxation: bool = False
) -> tuple[set[str] | None, set[str] | None, str]:
    """
    Returns (candidate_message_ids, candidate_user_ids, mode_label).
    If allow_relaxation=False, returns empty sets instead of widening filters.
    """
    msg_ids = narrow_message_ids(plan)
    if msg_ids is not None and msg_ids:
        user_ids = {u for u in _users_for_messages(msg_ids)}
        return msg_ids, user_ids, "strict"

    if not allow_relaxation:
        if msg_ids is not None and not msg_ids:
            return set(), set(), "empty"
        return msg_ids, None, "strict"

    # Optional relaxation: drop sentiment, then dates
    if (plan.filters or {}).get("sentiment_proxy"):
        f2 = dict(plan.filters or {})
        f2["sentiment_proxy"] = None
        p2 = QueryPlan(
            semantic_query=plan.semantic_query,
            filters=f2,
            time_range=dict(plan.time_range or {}),
            top_k=plan.top_k,
            intent=plan.intent,
            planner_backend=plan.planner_backend,
            qualifiers=list(plan.qualifiers or []),
            must_cooccur=plan.must_cooccur,
        )
        msg_ids = narrow_message_ids(p2)
        if msg_ids:
            return msg_ids, _users_for_messages(msg_ids), "no_sentiment"

    if plan.time_range:
        p3 = QueryPlan(
            semantic_query=plan.semantic_query,
            filters=dict(plan.filters or {}),
            time_range={},
            top_k=plan.top_k,
            intent=plan.intent,
            planner_backend=plan.planner_backend,
            qualifiers=list(plan.qualifiers or []),
            must_cooccur=plan.must_cooccur,
        )
        msg_ids = narrow_message_ids(p3)
        if msg_ids:
            return msg_ids, _users_for_messages(msg_ids), "no_dates"

    return set(), set(), "empty"


def _users_for_messages(message_ids: set[str]) -> set[str]:
    if not message_ids:
        return set()
    placeholders = ",".join("?" * len(message_ids))
    sql = f"SELECT DISTINCT user_id FROM user_turns WHERE message_id IN ({placeholders})"
    with db_session() as conn:
        rows = conn.execute(sql, list(message_ids)).fetchall()
    return {r["user_id"] for r in rows}

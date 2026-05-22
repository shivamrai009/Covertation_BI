"""V2: return all users matching SQL filters on user_turns."""
from __future__ import annotations

from src.config import LIST_USER_LIMIT
from src.plan_types import QueryPlan
from src.retrieval_v2.candidates import narrow_message_ids, resolve_candidates
from src.retrieval_v2.contamination import user_turn_matches_topics
from src.retrieval_v2.engine import retrieve_v2


def count_matching_users_v2(plan: QueryPlan) -> int:
    from src.db import db_session
    from src.retrieval_v2.candidates import _where_user_turns

    where, params = _where_user_turns(plan)
    filter_topics = (plan.filters or {}).get("topics")
    sql = f"SELECT user_id, text FROM user_turns WHERE {where}"
    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    users: set[str] = set()
    for row in rows:
        if filter_topics and not user_turn_matches_topics(row["text"], filter_topics):
            continue
        users.add(row["user_id"])
    return len(users)


def retrieve_cohort_v2(plan: QueryPlan, *, max_users: int | None = None) -> list:
    limit = max_users if max_users and max_users > 0 else LIST_USER_LIMIT
    if limit <= 0:
        limit = 10000
    msg_ids, _, _ = resolve_candidates(plan, allow_relaxation=False)
    if msg_ids is not None and not msg_ids:
        return []
    return retrieve_v2(plan, top_k=limit, cohort_mode=True)

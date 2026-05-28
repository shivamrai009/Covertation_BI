"""Sequential intent funnel — intersection of two retrieval cohorts."""
from __future__ import annotations

import re
from copy import deepcopy
from datetime import datetime

from src.plan_types import QueryPlan
from src.retrieval_bridge import retrieve

_FUNNEL_SPLITS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\band then\b", re.I), "and then"),
    (re.compile(r"\bfollowed by\b", re.I), "followed by"),
    (re.compile(r"\bthen asked\b", re.I), "then asked"),
    (re.compile(r"\bphir\b", re.I), "phir"),
    (re.compile(r"\buske baad\b", re.I), "uske baad"),
    (re.compile(r"\bthen later\b", re.I), "then later"),
]


def parse_funnel_queries(query: str) -> tuple[str, str] | None:
    """Split on first funnel trigger; return (step1, step2) or None."""
    for pat, _ in _FUNNEL_SPLITS:
        parts = pat.split(query, maxsplit=1)
        if len(parts) == 2:
            left, right = parts[0].strip(), parts[1].strip()
            if left and right:
                return left, right
    return None


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts[:19], fmt)
        except ValueError:
            continue
    return None


def _plan_for_subquery(base: QueryPlan, sub_query: str) -> QueryPlan:
    p = deepcopy(base)
    p.semantic_query = sub_query
    return p


def _hits_by_user(hits: list) -> dict[str, object]:
    best: dict[str, object] = {}
    for h in hits:
        uid = getattr(h, "user_id", "") or ""
        if not uid:
            continue
        if uid not in best:
            best[uid] = h
            continue
        sc = float(getattr(h, "score", 0) or 0)
        prev = float(getattr(best[uid], "score", 0) or 0)
        if sc > prev:
            best[uid] = h
    return best


def execute_funnel(
    query: str,
    plan: QueryPlan,
    *,
    funnel_steps: list[str] | None = None,
    top_k: int = 50,
) -> tuple[list, list[str]]:
    """
    Returns (funnel_user_rows, funnel_steps).
    funnel_user_rows: [{user_id, ts_event_1, ts_event_2, gap_seconds, ...}, ...]
    """
    steps = funnel_steps or list(parse_funnel_queries(query) or ())
    if len(steps) < 2:
        parsed = parse_funnel_queries(query)
        if not parsed:
            return [], []
        steps = [parsed[0], parsed[1]]

    q1, q2 = steps[0], steps[1]
    plan1 = _plan_for_subquery(plan, q1)
    plan2 = _plan_for_subquery(plan, q2)

    hits1 = retrieve(plan1, top_k=top_k, query_text=q1)
    hits2 = retrieve(plan2, top_k=top_k, query_text=q2)

    users1 = set(_hits_by_user(hits1).keys())
    users2 = set(_hits_by_user(hits2).keys())
    intersection = users1 & users2
    if not intersection:
        return [], [q1, q2]

    map1 = _hits_by_user(hits1)
    map2 = _hits_by_user(hits2)
    rows: list[dict] = []

    for uid in intersection:
        h1, h2 = map1[uid], map2[uid]
        ts1 = getattr(h1, "start_ts", "") or ""
        ts2 = getattr(h2, "start_ts", "") or ""
        dt1, dt2 = _parse_ts(ts1), _parse_ts(ts2)
        gap = None
        if dt1 and dt2:
            gap = (dt2 - dt1).total_seconds()
        rows.append(
            {
                "user_id": uid,
                "ts_event_1": ts1,
                "ts_event_2": ts2,
                "gap_seconds": gap if gap is not None else 0,
                "conversation_id": getattr(h2, "conversation_id", ""),
            }
        )

    rows.sort(key=lambda r: (r["gap_seconds"] if r["gap_seconds"] is not None else 0))
    return rows, [q1, q2]

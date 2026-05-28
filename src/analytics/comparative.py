"""Post-retrieval comparative breakdown by lender or topic."""
from __future__ import annotations

import re
from collections import defaultdict

from src.metadata import lenders_list, topics_list
from src.plan_types import QueryPlan


def _group_axis(query: str, plan: QueryPlan, hits: list) -> str:
    q = query.lower()
    if re.search(r"\b(lender|bank)\b", q):
        return "lender"
    if re.search(r"\b(product|topic)\b", q):
        return "topic"
    ft = (plan.filters or {}).get("topics") or []
    fl = (plan.filters or {}).get("lenders") or []
    if fl and not ft:
        return "lender"
    if ft and not fl:
        return "topic"
    for h in hits:
        if lenders_list(getattr(h, "lenders", "") or ""):
            return "lender"
    return "topic"


def _primary_group_label(hit, axis: str) -> str:
    if axis == "lender":
        ls = lenders_list(getattr(h, "lenders", "") or "")
        if ls:
            return ls[0]
    ts = topics_list(getattr(h, "topics", "") or "")
    if ts:
        return ts[0]
    return "unknown"


def build_comparative_table(
    query: str,
    plan: QueryPlan,
    hits: list,
) -> list[dict]:
    """
    Group distinct users by top lender/topic tag from retrieval hits.
    Returns [{group_label, user_count, sample_users}, ...] sorted by count desc.
    """
    if not hits:
        return []

    axis = _group_axis(query, plan, hits)
    by_group: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)

    for h in hits:
        uid = getattr(h, "user_id", "") or ""
        if not uid:
            continue
        label = _primary_group_label(h, axis)
        if uid in seen[label]:
            continue
        seen[label].add(uid)
        by_group[label].append(uid)

    ranked: list[dict] = []
    for label, user_ids in sorted(by_group.items(), key=lambda x: len(x[1]), reverse=True):
        ranked.append(
            {
                "group_label": label,
                "user_count": len(user_ids),
                "sample_users": user_ids[:3],
            }
        )
    return ranked

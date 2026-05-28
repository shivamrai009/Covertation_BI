"""Execute retrieval per decomposed subtask and merge results."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from src.config import TOP_K_CHUNKS
from src.plan_types import QueryPlan
from src.retrieval_bridge import retrieve


def _sub_plan(base: QueryPlan, semantic_query: str) -> QueryPlan:
    p = deepcopy(base)
    p.semantic_query = semantic_query
    # Each subtask uses semantic similarity (subquery from decomposer carries the intent).
    filters = dict(base.filters or {})
    filters["topics"] = []
    filters["lenders"] = []
    p.filters = filters
    p.must_cooccur = False
    return p


def execute_decomposed_retrieval(
    plan: QueryPlan,
    decomposition: dict,
    query: str,
) -> tuple[list, list[dict], str]:
    """
    Run semantic retrieval per subtask; merge by combine_mode.
    Returns (hits, subtask_stats, sql_preview_label).
    """
    subtasks = [
        st
        for st in (decomposition.get("subtasks") or [])
        if (st.get("task_type") or "retrieval") == "retrieval"
    ]
    if not subtasks:
        hits = retrieve(plan, query_text=query)
        return hits, [], plan.sql_preview or "semantic (single)"

    combine = (decomposition.get("combine_mode") or "union").lower()
    per_subtask_users: list[set[str]] = []
    user_best: dict[str, object] = {}
    user_labels: dict[str, set[str]] = defaultdict(set)
    subtask_stats: list[dict] = []

    k_each = max(8, TOP_K_CHUNKS // max(len(subtasks), 1))

    for st in subtasks:
        sq = st.get("semantic_query") or query
        label = st.get("label") or f"Subtask {st.get('id', '?')}"
        sub = _sub_plan(plan, sq)
        hits = retrieve(sub, top_k=k_each, query_text=sq)
        uids = {getattr(h, "user_id", "") for h in hits if getattr(h, "user_id", "")}
        per_subtask_users.append(uids)
        subtask_stats.append(
            {
                "id": st.get("id"),
                "label": label,
                "semantic_query": sq,
                "users_matched": len(uids),
            }
        )
        for h in hits:
            uid = getattr(h, "user_id", "") or ""
            if not uid:
                continue
            user_labels[uid].add(label)
            prev = user_best.get(uid)
            if prev is None or float(getattr(h, "score", 0) or 0) > float(getattr(prev, "score", 0) or 0):
                user_best[uid] = h

    if combine == "intersection" and len(per_subtask_users) > 1:
        allowed = set.intersection(*per_subtask_users) if per_subtask_users else set()
        user_best = {uid: h for uid, h in user_best.items() if uid in allowed}

    merged = list(user_best.values())
    for h in merged:
        uid = getattr(h, "user_id", "")
        labels = sorted(user_labels.get(uid, []))
        n = len(labels)
        boost = 1.0 + 0.08 * max(0, n - 1)
        h.score = float(getattr(h, "score", 0) or 0) * boost
        reason = f"prompt_decomposition ({n} subtask{'s' if n != 1 else ''}): {', '.join(labels)}"
        if hasattr(h, "match_reason"):
            h.match_reason = reason
        else:
            try:
                h.match_reason = reason
            except Exception:
                pass

    merged.sort(key=lambda x: float(getattr(x, "score", 0) or 0), reverse=True)
    preview = f"decomposed_retrieval × {len(subtasks)} subtasks ({combine})"
    return merged[:TOP_K_CHUNKS], subtask_stats, preview

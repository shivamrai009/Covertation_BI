"""KPI and breakdown computation for analyst dashboard."""
from __future__ import annotations

import statistics
from collections import defaultdict

from src.analytics.execute import score_stats_for_users
from src.analytics.query_types import STRUCTURED_TYPES
from src.plan_types import QueryPlan


def compute_kpis(query_type: str, hits: list, total: int | None, plan: QueryPlan) -> dict:
    user_ids = list({h.user_id for h in hits})
    high_risk = sum(1 for h in hits if getattr(h, "sentiment_proxy", "") == "negative")
    import re

    score_query = query_type in STRUCTURED_TYPES or "credit" in (plan.analytics or {}).get("description", "")
    scores = []
    if score_query:
        for h in hits:
            for m in re.finditer(r"\b([3-9]\d{2})\b", h.chunk_text or ""):
                v = int(m.group(1))
                if 300 <= v <= 900:
                    scores.append(v)
                    break
    stats = score_stats_for_users(user_ids) if score_query else {}
    if scores and not stats.get("avg"):
        stats["avg"] = round(sum(scores) / len(scores), 1)
        stats["median"] = statistics.median(scores)
    return {
        "matching_users": total if total is not None else len(user_ids),
        "users_in_view": len(user_ids),
        "high_risk_users": high_risk,
        "avg_score": stats.get("avg"),
        "median_score": stats.get("median"),
        "escalation_count": high_risk,
        "query_type": query_type,
        "engine": plan.query_mode,
    }

"""Analyst dashboard payload — KPIs, breakdowns, drilldown table."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.analytics.metrics import compute_kpis
from src.analytics.query_types import STRUCTURED_TYPES
from src.analyst_report import build_cohorts, build_user_insights, executive_summary
from src.plan_types import QueryPlan


def _score_from_hit(h) -> int | None:
    for m in re.finditer(r"\b([3-9]\d{2})\b", h.chunk_text or ""):
        v = int(m.group(1))
        if 300 <= v <= 900:
            return v
    return None


def build_distributions(hits: list, query_type: str) -> list[dict]:
    if query_type not in STRUCTURED_TYPES and not any(_score_from_hit(h) for h in hits):
        return []
    buckets = [("<500", 0, 499), ("500–649", 500, 649), ("650–749", 650, 749), ("750+", 750, 900)]
    counts = {b[0]: 0 for b in buckets}
    for h in hits:
        v = _score_from_hit(h)
        if v is None:
            continue
        for name, lo, hi in buckets:
            if lo <= v <= hi:
                counts[name] += 1
                break
    return [{"name": k, "count": counts[k]} for k, _, _ in buckets]


def build_insights(query_type: str, hits: list, total: int | None, engine: str = "") -> list[str]:
    lines: list[str] = []
    if engine == "satisfaction":
        lines.append("Matched positive satisfaction phrases in customer messages.")
    elif query_type in STRUCTURED_TYPES:
        lines.append("Results from structured facts (SQL), not semantic similarity.")
    if total == 0:
        lines.append("No users match — extraction may lack facts for this condition.")
    elif total == 1:
        lines.append("Single-user match — high precision analytical filter.")
    dist = build_distributions(hits, query_type)
    top = max(dist, key=lambda d: d["count"], default=None)
    if top and top["count"]:
        lines.append(f"Largest bucket: {top['name']} ({top['count']} users).")
    return lines[:4]


def build_drilldown_table(insights, hits) -> list[dict]:
    hit_map = {h.user_id: h for h in hits}
    rows = []
    for u in insights:
        h = hit_map.get(u.user_id)
        score = _score_from_hit(h) if h else None
        reopen = 0
        if h and "reopen_count=" in (h.chunk_text or ""):
            m = re.search(r"reopen_count=(\d+)", h.chunk_text)
            if m:
                reopen = int(m.group(1))
        preview = (u.snippets[0][:120] + "…") if u.snippets else ""
        rows.append({
            "user_id": u.user_id,
            "rank": u.rank,
            "latest_score": score,
            "risk": u.risk,
            "lender": (u.lenders[0] if u.lenders else "—"),
            "topics": ", ".join(u.topics[:2]) or "—",
            "last_activity": u.last_active or "—",
            "reopen_count": reopen,
            "sentiment": u.sentiment,
            "why_matched": u.why_matched[0] if u.why_matched else "",
            "evidence_preview": preview,
            "confidence": u.confidence,
        })
    return rows


def build_dashboard_report(
    query: str,
    plan: QueryPlan,
    hits: list,
    *,
    query_type: str,
    engine: str,
    total: int | None,
    sql_preview: str,
    mode: str = "executive",
) -> dict[str, Any]:
    plan.query_mode = engine
    max_rows = 5000 if query_type in STRUCTURED_TYPES else 50
    insights = build_user_insights(query, plan, hits[:max_rows])
    cohorts = build_cohorts(insights)
    kpis = compute_kpis(query_type, hits, total, plan)
    kpis["analytical_filter"] = (plan.analytics or {}).get("description", "")
    metrics = {
        "users_shown": len(insights),
        "total_matching_users": total,
        "high_confidence": sum(1 for u in insights if u.confidence == "high"),
        "negative_sentiment": sum(1 for u in insights if u.sentiment == "negative"),
        "escalation_risk": sum(1 for u in insights if u.risk == "high"),
        "intent": plan.intent,
        **{k: v for k, v in kpis.items() if k not in ("users_shown",)},
    }
    return {
        "mode": mode,
        "query_type": query_type,
        "query_mode": engine,
        "engine": engine,
        "analytics": plan.analytics or {},
        "sql_preview": sql_preview,
        "executive_summary": executive_summary(query, plan, metrics, cohorts),
        "kpis": kpis,
        "metrics": metrics,
        "cohorts": cohorts,
        "breakdowns": {
            "by_topic": cohorts.get("by_topic", []),
            "by_lender": cohorts.get("by_lender", []),
            "by_risk": cohorts.get("by_risk", []),
            "by_sentiment": cohorts.get("by_sentiment", []),
            "by_score_bucket": build_distributions(hits, query_type),
        },
        "distributions": build_distributions(hits, query_type),
        "insights": build_insights(query_type, hits, total, engine),
        "drilldown_table": build_drilldown_table(insights, hits),
        "user_table": build_drilldown_table(insights, hits),
        "users": [
            {
                "user_id": u.user_id,
                "rank": u.rank,
                "confidence": u.confidence,
                "why_matched": u.why_matched,
                "topics": u.topics,
                "lenders": u.lenders,
                "sentiment": u.sentiment,
                "snippets": u.snippets if mode == "investigation" else [],
                "signals": u.signals,
                "risk": u.risk,
                "last_active": u.last_active,
            }
            for u in insights
        ],
    }

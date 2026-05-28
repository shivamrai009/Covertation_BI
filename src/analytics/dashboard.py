"""Analyst dashboard payload — KPIs, breakdowns, drilldown table."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.analytics.metrics import compute_kpis
from src.analytics.satisfaction import SATISFACTION_FALLBACK_INSIGHT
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


def build_insights(
    query_type: str,
    hits: list,
    total: int | None,
    engine: str = "",
    *,
    satisfaction_fallback: bool = False,
    query_hint: str = "",
    prompt_decomposition: dict | None = None,
) -> list[str]:
    lines: list[str] = []
    if engine == "decomposed_retrieval":
        pd = prompt_decomposition or {}
        n = len(pd.get("subtasks") or [])
        mode = pd.get("combine_mode") or "union"
        lines.append(
            f"Query decomposed into {n} subtasks — semantic retrieval each, merged ({mode})."
        )
    elif satisfaction_fallback:
        lines.append(SATISFACTION_FALLBACK_INSIGHT)
    if query_hint:
        lines.append(query_hint)
    if engine == "satisfaction" and not satisfaction_fallback:
        lines.append("Matched sentiment phrases in customer messages.")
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
        matched_detail = getattr(h, "sub_queries_matched", None) if h else None
        why_tooltip = ""
        if matched_detail:
            why_tooltip = "; ".join(
                f"#{m.get('sub_query_id')}: {m.get('score', 0):.2f}" for m in matched_detail
            )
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
            "why_matched_tooltip": why_tooltip,
            "evidence_preview": preview,
            "confidence": u.confidence,
        })
    return rows


def generate_narrative(report: dict, plan: QueryPlan) -> str:
    """Deterministic one-line summary; never raises."""
    try:
        n = report.get("total_user_count")
        if n is None:
            n = len(report.get("users") or [])
        filters = plan.filters or {}
        topics = filters.get("topics") or []
        topic = topics[0].replace("_", " ") if topics else "the topic"
        lenders = filters.get("lenders") or []
        lender = lenders[0] if lenders else None
        qualifiers = getattr(plan, "qualifiers", None) or []
        qualifier = qualifiers[0] if qualifiers else None

        parts = [f"Found {n} users"]
        if qualifier:
            parts.append(f"enquiring about {qualifier} {topic}")
        elif topic and topic != "the topic":
            parts.append(f"enquiring about {topic}")
        if lender:
            parts.append(f"from {str(lender).upper()}")

        warnings: list[str] = []
        relaxed = report.get("relaxation_applied") or getattr(plan, "relaxation_applied", None) or []
        if relaxed:
            warnings.append(
                f"Note: {', '.join(relaxed)} filter relaxed — no results in range."
            )
        comp = report.get("comparative_table") or []
        if comp:
            top = comp[0]
            warnings.append(
                f"Top group: {top.get('group_label', '?')} ({top.get('user_count', 0)} users)."
            )

        body = ". ".join(parts) + "."
        if warnings:
            body += " " + " ".join(warnings)
        return body
    except Exception:
        return ""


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
    comparative_table: list | None = None,
    funnel_users: list | None = None,
    funnel_steps: list | None = None,
    satisfaction_fallback: bool = False,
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
    report = {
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
        "insights": build_insights(
            query_type,
            hits,
            total,
            engine,
            satisfaction_fallback=satisfaction_fallback,
            query_hint=getattr(plan, "query_hint", "") or "",
            prompt_decomposition=getattr(plan, "prompt_decomposition", None) or {},
        ),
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
    if comparative_table is not None:
        report["comparative_table"] = comparative_table
    if funnel_users is not None:
        report["funnel_users"] = funnel_users
    if funnel_steps is not None:
        report["funnel_steps"] = funnel_steps
    report["total_user_count"] = total
    report["relaxation_applied"] = getattr(plan, "relaxation_applied", None) or []
    report["query_hint"] = getattr(plan, "query_hint", "") or ""
    report["query_vague"] = getattr(plan, "query_vague", False)
    report["narrative"] = generate_narrative(report, plan)
    return report

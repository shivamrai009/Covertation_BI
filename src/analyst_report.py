"""Business-facing analyst report from retrieval hits (no LLM)."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from src.behavior_signals import extract_signals, risk_level
from src.evidence_select import mmr_snippets, user_sentences
from src.metadata import extract_user_text, topics_list, lenders_list, detect_topics_regex
from src.plan_types import QueryPlan


@dataclass
class UserInsight:
    user_id: str
    rank: int
    confidence: str
    confidence_score: float
    why_matched: list[str]
    topics: list[str]
    lenders: list[str]
    sentiment: str
    snippets: list[str]
    signals: list[str]
    risk: str
    last_active: str
    hit_count: int = 1


def _confidence(hit) -> tuple[str, float]:
    rerank = float(getattr(hit, "rerank_score", 0) or 0)
    score = float(getattr(hit, "score", 0) or getattr(hit, "vector_score", 0) or 0)
    vector = float(getattr(hit, "vector_score", 0) or 0)
    flags = getattr(hit, "contamination_flags", None) or []
    if rerank >= 0.05:
        raw = 0.5 * rerank + 0.35 * min(score, 1.0) + 0.15 * getattr(hit, "rrf_score", 0)
    else:
        raw = 0.75 * vector + 0.25 * min(score, 1.0)
    if flags:
        raw *= 0.6
    if raw >= 0.55:
        return "high", round(raw, 2)
    if raw >= 0.38:
        return "medium", round(raw, 2)
    return "low", round(raw, 2)


def _why_matched(query: str, plan: QueryPlan, hit, user_text: str) -> list[str]:
    reasons: list[str] = []
    if getattr(plan, "query_mode", "") == "pure_semantic":
        matched = getattr(hit, "sub_queries_matched", None) or []
        match_count = len(matched) or getattr(hit, "hit_count", 1)
        best_score = max((m.get("score", 0) for m in matched), default=getattr(hit, "vector_score", 0) or 0)
        return [f"Matched {match_count} sub-queries · best score {best_score:.2f}"]
    if getattr(plan, "query_mode", "") == "satisfaction":
        reasons.append("Positive satisfaction language in customer message")
        return reasons[:4]
    if getattr(plan, "query_mode", "") in ("analytics", "aggregation", "comparison") and (plan.analytics or {}).get("description"):
        desc = plan.analytics["description"]
        for m in re.finditer(r"\b([3-9]\d{2})\b", user_text):
            v = int(m.group(1))
            if 300 <= v <= 900:
                reasons.append(f"Structured fact: credit score **{v}** ({desc})")
                break
        if not reasons:
            conf = getattr(hit, "metadata_score", 0) or 0
            reasons.append(f"Matches analytical filter: {desc} (confidence {conf:.0%})")
        return reasons[:4]
    ft = (plan.filters or {}).get("topics") or []
    fl = (plan.filters or {}).get("lenders") or []
    user_topics = set(detect_topics_regex(user_text, only_topics=ft)) if ft else set()
    ht = user_topics or set(topics_list(hit.topics or ""))
    hl = set(lenders_list(hit.lenders or ""))
    if ft and user_topics & set(ft):
        reasons.append(f"Topic in customer message: {', '.join(sorted(user_topics & set(ft)))}")
    elif ft and ht & set(ft):
        reasons.append(f"Indexed topic (verify in snippet): {', '.join(sorted(ht & set(ft)))}")
    if fl and hl & set(fl):
        reasons.append(f"Lender match: {', '.join(sorted(hl & set(fl)))}")
    if (plan.filters or {}).get("sentiment_proxy") == "negative" and hit.sentiment_proxy == "negative":
        reasons.append("Negative customer sentiment")
    qwords = set(w for w in query.lower().split() if len(w) > 3)
    ut = user_text.lower()
    hits = [w for w in qwords if w in ut][:3]
    if hits:
        reasons.append(f"Query terms in message: {', '.join(hits)}")
    if getattr(hit, "hit_count", 1) > 1:
        reasons.append(f"Multiple matching turns ({hit.hit_count})")
    if not reasons:
        reasons.append("Semantic relevance to query")
    return reasons[:4]


def build_user_insights(query: str, plan: QueryPlan, hits: list) -> list[UserInsight]:
    insights: list[UserInsight] = []
    for i, hit in enumerate(hits, start=1):
        user_text = extract_user_text(hit.chunk_text or "")
        sents = user_sentences(hit.chunk_text or "")
        snippets = mmr_snippets(plan.semantic_query or query, sents, k=3)
        topics = topics_list(hit.topics or "")
        lenders = lenders_list(hit.lenders or "")
        sigs = extract_signals(user_text, topics, hit.sentiment_proxy or "neutral")
        conf_label, conf_score = _confidence(hit)
        insights.append(
            UserInsight(
                user_id=hit.user_id,
                rank=i,
                confidence=conf_label,
                confidence_score=conf_score,
                why_matched=_why_matched(query, plan, hit, user_text),
                topics=topics,
                lenders=lenders,
                sentiment=hit.sentiment_proxy or "neutral",
                snippets=snippets,
                signals=sigs,
                risk=risk_level(sigs),
                last_active=getattr(hit, "start_ts", "") or "",
                hit_count=getattr(hit, "hit_count", 1),
            )
        )
    return insights


def build_cohorts(insights: list[UserInsight]) -> dict[str, list[dict]]:
    by_topic: dict[str, list[str]] = defaultdict(list)
    by_lender: dict[str, list[str]] = defaultdict(list)
    by_sentiment: dict[str, list[str]] = defaultdict(list)
    by_risk: dict[str, list[str]] = defaultdict(list)
    for u in insights:
        for t in u.topics[:2] or ["general"]:
            by_topic[t].append(u.user_id)
        for l in u.lenders[:1] or []:
            by_lender[l].append(u.user_id)
        by_sentiment[u.sentiment].append(u.user_id)
        by_risk[u.risk].append(u.user_id)
    def pack(m):
        return [{"name": k, "count": len(v), "user_ids": v[:10]} for k, v in sorted(m.items(), key=lambda x: -len(x[1]))]
    return {
        "by_topic": pack(by_topic),
        "by_lender": pack(by_lender),
        "by_sentiment": pack(by_sentiment),
        "by_risk": pack(by_risk),
    }


def build_metrics(query: str, plan: QueryPlan, insights: list[UserInsight], total: int | None) -> dict:
    high_risk = sum(1 for u in insights if u.risk == "high")
    neg = sum(1 for u in insights if u.sentiment == "negative")
    return {
        "users_shown": len(insights),
        "total_matching_users": total,
        "high_confidence": sum(1 for u in insights if u.confidence == "high"),
        "negative_sentiment": neg,
        "escalation_risk": high_risk,
        "intent": plan.intent,
    }


def executive_summary(query: str, plan: QueryPlan, metrics: dict, cohorts: dict) -> str:
    n = metrics.get("users_shown", 0)
    total = metrics.get("total_matching_users")
    if total == 0 or (total is None and n == 0):
        if getattr(plan, "query_mode", "") in ("pure_semantic", "comparative", "funnel"):
            return (
                f"**0** users matched your criteria for: *{query}*. "
                f"No conversations met the required semantic similarity thresholds."
            )
        return f"**0** users matched your criteria for: *{query}*."
    if getattr(plan, "query_mode", "") == "satisfaction":
        return (
            f"**{total or n}** customers expressed positive satisfaction matching your query. "
            f"Matched from message text patterns, not whole-corpus retrieval."
        )
    if getattr(plan, "query_mode", "") in ("analytics", "aggregation", "behavioral", "comparison"):
        desc = (plan.analytics or {}).get("description", "analytical filter")
        if total is not None:
            return (
                f"**{total}** customers match **{desc}** (structured analytics, not semantic search). "
                f"Evidence from extracted message facts."
            )
    if total is not None and total > 0:
        if n >= total:
            count_line = f"**{total}** customers match your criteria"
        else:
            count_line = f"Showing **{n}** of **{total}** matching customers"
    else:
        count_line = f"**{n}** customers match your criteria"
    if getattr(plan, "query_mode", "") == "pure_semantic":
        return (
            f"**{total or n}** customers matched via weighted semantic similarity "
            f"across decomposed sub-queries for: *{query}*."
        )
    top_topic = (cohorts.get("by_topic") or [{}])[0]
    top_name = top_topic.get("name", "")
    extra = f" Top theme: **{top_name}** ({top_topic.get('count', 0)} in view)." if top_name else ""
    risk = metrics.get("escalation_risk", 0)
    risk_note = f" **{risk}** show escalation risk." if risk else ""
    return f"{count_line} for: *{query}*.{extra}{risk_note}"


def _score_buckets_from_hits(hits: list) -> list[dict]:
    buckets = [
        ("<500", 0, 499),
        ("500–649", 500, 649),
        ("650–749", 650, 749),
        ("750+", 750, 900),
    ]
    counts = {b[0]: 0 for b in buckets}
    for hit in hits:
        text = hit.chunk_text or ""
        v = None
        for m in re.finditer(r"\b([3-9]\d{2})\b", text):
            n = int(m.group(1))
            if 300 <= n <= 900:
                v = n
                break
        if v is None:
            continue
        for name, lo, hi in buckets:
            if lo <= v <= hi:
                counts[name] += 1
                break
    return [{"name": k, "count": counts[k]} for k, _, _ in buckets]


def build_user_table(insights: list[UserInsight], hits: list) -> list[dict]:
    hit_by_user = {h.user_id: h for h in hits}
    rows = []
    for u in insights:
        h = hit_by_user.get(u.user_id)
        score = None
        if h:
            for m in re.finditer(r"\b([3-9]\d{2})\b", h.chunk_text or ""):
                n = int(m.group(1))
                if 300 <= n <= 900:
                    score = n
                    break
        rows.append(
            {
                "user_id": u.user_id,
                "rank": u.rank,
                "score": score,
                "risk": u.risk,
                "sentiment": u.sentiment,
                "confidence": u.confidence,
                "why_matched": u.why_matched[0] if u.why_matched else "",
                "has_evidence": bool(u.snippets),
            }
        )
    return rows


def build_analyst_report(
    query: str,
    plan: QueryPlan,
    hits: list,
    *,
    total_user_count: int | None = None,
    mode: str = "executive",
    analytical=None,
) -> dict[str, Any]:
    max_cards = 25 if plan.query_mode == "analytical" else 5000
    insights = build_user_insights(query, plan, hits[:max_cards])
    cohorts = build_cohorts(insights)
    metrics = build_metrics(query, plan, insights, total_user_count)
    metrics["query_mode"] = plan.query_mode
    if plan.query_mode == "analytical":
        metrics["analytical_filter"] = (plan.analytics or {}).get("description", "")
    distributions = _score_buckets_from_hits(hits) if plan.query_mode == "analytical" else []
    user_table = build_user_table(insights, hits)
    return {
        "mode": mode,
        "query_mode": plan.query_mode,
        "analytics": plan.analytics or {},
        "sql_preview": plan.sql_preview or "",
        "executive_summary": executive_summary(query, plan, metrics, cohorts),
        "metrics": metrics,
        "cohorts": cohorts,
        "distributions": distributions,
        "user_table": user_table,
        "users": [
            {
                "user_id": u.user_id,
                "rank": u.rank,
                "confidence": u.confidence,
                "confidence_score": u.confidence_score if mode == "analyst" else None,
                "why_matched": u.why_matched,
                "topics": u.topics,
                "lenders": u.lenders,
                "sentiment": u.sentiment,
                "snippets": u.snippets,
                "signals": u.signals,
                "risk": u.risk,
                "last_active": u.last_active,
            }
            for u in insights
        ],
    }


def report_to_markdown(report: dict) -> str:
    lines = [
        report["executive_summary"],
        f"\nType: {report.get('query_type', '')} · Engine: {report.get('engine', '')}",
    ]
    comp = report.get("comparative_table") or []
    if comp:
        total = report.get("total_user_count") or report.get("metrics", {}).get(
            "total_matching_users"
        )
        labeled = sum(int(r.get("user_count") or 0) for r in comp)
        top = comp[0]
        lines.append(
            f"\n**Top lender:** {top.get('group_label', '?')} "
            f"({top.get('user_count', 0)} users"
            + (f" of {labeled} with known lender" if labeled else "")
            + ")."
        )
        lines.append("\n### By lender")
        for i, row in enumerate(comp[:12], 1):
            lines.append(
                f"{i}. **{row.get('group_label', '?')}** — {row.get('user_count', 0)} users"
            )
        if total and labeled < int(total):
            lines.append(
                f"\n_{int(total) - labeled} retrieved users have no lender tag in the corpus._"
            )
    narrative = (report.get("narrative") or "").strip()
    if narrative and not comp:
        lines.append(f"\n{narrative}")
    kpis = report.get("kpis") or report.get("metrics") or {}
    for k in ("matching_users", "avg_score", "median_score", "high_risk_users"):
        if k in kpis and kpis[k] is not None:
            lines.append(f"- {k.replace('_', ' ')}: {kpis[k]}")
    for line in (report.get("insights") or [])[:3]:
        lines.append(f"- {line}")
    return "\n".join(lines)

"""Automated retrieval failure analysis (no retrieval changes)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.human_eval.paths import POOL_MANIFEST_DIR, REPORTS_DIR, RUNS_DIR
from src.metadata import chunk_user_matches_filter_topics, detect_topics, extract_user_text


def _load_run(system: str, query_id: str) -> list[dict]:
    p = RUNS_DIR / system / f"{query_id}.json"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _load_manifest(query_id: str) -> dict:
    p = POOL_MANIFEST_DIR / f"{query_id}.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def analyze_hit(hit: dict, *, filter_topics: list[str] | None = None) -> list[str]:
    flags: list[str] = []
    text = hit.get("evidence_text") or ""
    user_text = extract_user_text(text) or text

    if "[assistant]" in text and not user_text.strip():
        flags.append("assistant_contamination")
    if user_text and filter_topics and not chunk_user_matches_filter_topics(
        f"[user] {user_text}", filter_topics
    ):
        flags.append("false_positive_topic")
    if user_text:
        detected = detect_topics(user_text)
        if not detected and hit.get("vector_score", 0) > 0.5:
            flags.append("weak_semantic_match")
    if hit.get("bm25_score", 0) > 0 and hit.get("vector_score", 0) < 0.3:
        flags.append("bm25_only_hit")
    if hit.get("vector_score", 0) > 0.5 and hit.get("bm25_score", 0) == 0:
        flags.append("dense_only_hit")
    if hit.get("rerank_score", 0) < 0.15 and hit.get("rrf_score", 0) > 0.02:
        flags.append("reranker_failure")
    if hit.get("contamination_flags"):
        flags.extend(hit["contamination_flags"])

    non_ascii = sum(1 for c in user_text if ord(c) > 127)
    if user_text and non_ascii / max(len(user_text), 1) > 0.35:
        if hit.get("vector_score", 0) < 0.4:
            flags.append("multilingual_failure")

    return list(dict.fromkeys(flags))


def analyze_query(
    query_id: str,
    *,
    filter_topics: list[str] | None = None,
    qrel: dict[str, int] | None = None,
) -> dict[str, Any]:
    v1 = _load_run("v1", query_id)
    v2 = _load_run("v2", query_id)
    manifest = _load_manifest(query_id)

    def enrich(hits: list[dict], system: str) -> list[dict]:
        out = []
        for h in hits[:10]:
            flags = analyze_hit(h, filter_topics=filter_topics)
            grade = (qrel or {}).get(h.get("user_id"), 0)
            out.append(
                {
                    "user_id": h.get("user_id"),
                    "rank": h.get("rank"),
                    "system": system,
                    "flags": flags,
                    "human_grade": grade,
                    "is_false_positive": grade == 0 and h.get("rank", 99) <= 10,
                }
            )
        return out

    v1_issues = enrich(v1, "v1")
    v2_issues = enrich(v2, "v2")
    flag_counts: dict[str, int] = defaultdict(int)
    for row in v1_issues + v2_issues:
        for fl in row["flags"]:
            flag_counts[fl] += 1

    false_pos_v1 = sum(1 for r in v1_issues if r["is_false_positive"])
    false_pos_v2 = sum(1 for r in v2_issues if r["is_false_positive"])

    return {
        "query_id": query_id,
        "v1_top10_issues": v1_issues,
        "v2_top10_issues": v2_issues,
        "flag_counts": dict(flag_counts),
        "false_positives_top10_v1": false_pos_v1,
        "false_positives_top10_v2": false_pos_v2,
        "manifest_slots": len(manifest.get("slots") or {}),
    }


def worst_queries(
    per_query_metrics: list[dict],
    *,
    metric: str = "ndcg_at_10",
    system: str = "v2",
    n: int = 10,
) -> list[dict]:
    rows = [m for m in per_query_metrics if m.get("system") == system]
    rows.sort(key=lambda x: x.get(metric, 0))
    return rows[:n]


def build_contamination_report(query_ids: list[str], items_by_id: dict) -> dict:
    report = {"queries": [], "summary": defaultdict(int)}
    for qid in query_ids:
        item = items_by_id.get(qid, {})
        topics = item.get("expected_topics")
        analysis = analyze_query(qid, filter_topics=topics)
        report["queries"].append(analysis)
        for fl, c in analysis["flag_counts"].items():
            report["summary"][fl] += c
    report["summary"] = dict(report["summary"])
    return report


def write_error_report(
    query_ids: list[str],
    items_by_id: dict,
    *,
    output_path: Path | None = None,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = output_path or REPORTS_DIR / "error_analysis.yaml"
    report = build_contamination_report(query_ids, items_by_id)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(report, f, allow_unicode=True, sort_keys=False)
    return path

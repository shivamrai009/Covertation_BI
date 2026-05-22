"""TREC-style qrels load/save/merge."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.human_eval.paths import HUMAN_QRELS_PATH, JUDGMENTS_DIR

RELEVANCE_GRADES = (0, 1, 2, 3)
GRADE_LABELS = {
    0: "irrelevant",
    1: "weakly_relevant",
    2: "relevant",
    3: "highly_relevant",
}


def empty_qrels_doc() -> dict[str, Any]:
    return {
        "version": 2,
        "description": "Human relevance judgments (TREC qrels). Grades 0-3.",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "queries": {},
    }


def load_qrels(path: Path | None = None) -> dict[str, dict[str, int]]:
    path = path or HUMAN_QRELS_PATH
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "queries" in data:
        out: dict[str, dict[str, int]] = {}
        for qid, body in (data.get("queries") or {}).items():
            rels = body.get("relevances") if isinstance(body, dict) else body
            if rels:
                out[qid] = {str(uid): int(g) for uid, g in rels.items()}
        return out
    return {qid: {str(uid): int(g) for uid, g in rels.items()} for qid, rels in data.items()}


def save_qrels(
    qrels: dict[str, dict[str, int]],
    path: Path | None = None,
    *,
    meta: dict | None = None,
) -> None:
    path = path or HUMAN_QRELS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = empty_qrels_doc()
    if meta:
        doc.update(meta)
    for qid, rels in sorted(qrels.items()):
        doc["queries"][qid] = {
            "relevances": {uid: int(g) for uid, g in sorted(rels.items())},
            "n_judged": len(rels),
        }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


def load_judgment_file(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def judgments_for_query(query_id: str) -> list[dict]:
    files = sorted(JUDGMENTS_DIR.glob(f"*_{query_id}.yaml"))
    out = []
    for p in files:
        doc = load_judgment_file(p)
        if doc.get("query_id") == query_id:
            out.append(doc)
    return out


def merge_judgments(
    query_id: str,
    *,
    strategy: str = "majority",
    min_grade_for_relevant: int = 2,
) -> tuple[dict[str, int], dict[str, Any]]:
    """
    Merge multiple annotator files for one query.
    Returns (user_id -> grade, disagreement_report).
    """
    docs = judgments_for_query(query_id)
    if not docs:
        return {}, {"annotators": 0}

    from src.human_eval.paths import POOL_MANIFEST_DIR

    mp = POOL_MANIFEST_DIR / f"{query_id}.yaml"
    slot_map = {}
    if mp.exists():
        with open(mp, encoding="utf-8") as f:
            slot_map = (yaml.safe_load(f) or {}).get("slots") or {}

    by_user: dict[str, list[int]] = defaultdict(list)
    for doc in docs:
        for slot_id, label in (doc.get("labels") or {}).items():
            grade = int(label.get("grade", label) if isinstance(label, dict) else label)
            if grade not in RELEVANCE_GRADES:
                continue
            uid = (label.get("user_id") if isinstance(label, dict) else None) or (
                slot_map.get(slot_id) or {}
            ).get("user_id")
            if not uid:
                continue
            by_user[uid].append(grade)

    merged: dict[str, int] = {}
    disagreements: list[dict] = []

    for uid, grades in by_user.items():
        if strategy == "mean_round":
            g = int(round(sum(grades) / len(grades)))
        elif strategy == "max":
            g = max(grades)
        else:
            counts: dict[int, int] = defaultdict(int)
            for g in grades:
                counts[g] += 1
            g = max(counts.keys(), key=lambda k: (counts[k], k))
        merged[uid] = max(0, min(3, g))
        if len(set(grades)) > 1:
            disagreements.append({"user_id": uid, "grades": grades})

    report = {
        "annotators": len(docs),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements[:20],
        "n_merged": len(merged),
        "n_relevant": sum(1 for g in merged.values() if g >= min_grade_for_relevant),
    }
    return merged, report


def merge_all_queries(
    query_ids: list[str],
    output_path: Path | None = None,
) -> dict[str, dict[str, int]]:
    all_qrels: dict[str, dict[str, int]] = {}
    reports = {}
    for qid in query_ids:
        merged, rep = merge_judgments(qid)
        if merged:
            all_qrels[qid] = merged
            reports[qid] = rep
    save_qrels(
        all_qrels,
        output_path or HUMAN_QRELS_PATH,
        meta={"merge_reports": reports, "source": "human_judgments"},
    )
    return all_qrels

"""Export blind candidate pools from V1 and V2 (read-only retrieval calls)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.human_eval.blind import build_blind_pool
from src.human_eval.paths import POOL_BLIND_DIR, POOL_MANIFEST_DIR, RUNS_DIR
from src.human_eval.plans import plan_from_benchmark
from src.retrieval import retrieve as retrieve_v1
from src.retrieval_v2.engine import retrieve_v2


def _hit_to_dict(hit, system: str, rank: int) -> dict:
    return {
        "user_id": hit.user_id,
        "chunk_id": getattr(hit, "chunk_id", ""),
        "evidence_text": hit.chunk_text,
        "system": system,
        "rank": rank,
        "vector_score": getattr(hit, "vector_score", None),
        "bm25_score": getattr(hit, "bm25_score", None),
        "rrf_score": getattr(hit, "rrf_score", None),
        "rerank_score": getattr(hit, "rerank_score", None),
        "contamination_flags": getattr(hit, "contamination_flags", []) or [],
    }


def retrieve_both(plan, *, top_k: int = 50) -> tuple[list, list]:
    v1 = retrieve_v1(plan, top_k=top_k)
    v2 = retrieve_v2(plan, top_k=top_k)
    return v1, v2


def build_candidate_union(v1_hits: list, v2_hits: list) -> list[dict]:
    by_user: dict[str, dict] = {}
    for rank, h in enumerate(v1_hits, start=1):
        uid = h.user_id
        if not uid:
            continue
        entry = by_user.setdefault(
            uid,
            {"user_id": uid, "evidence_text": h.chunk_text, "systems": [], "v1_rank": None, "v2_rank": None},
        )
        entry["systems"].append("v1")
        entry["v1_rank"] = rank
        if not entry.get("evidence_text"):
            entry["evidence_text"] = h.chunk_text

    for rank, h in enumerate(v2_hits, start=1):
        uid = h.user_id
        if not uid:
            continue
        entry = by_user.setdefault(
            uid,
            {"user_id": uid, "evidence_text": h.chunk_text, "systems": [], "v1_rank": None, "v2_rank": None},
        )
        if "v2" not in entry["systems"]:
            entry["systems"].append("v2")
        entry["v2_rank"] = rank
        if len(h.chunk_text or "") > len(entry.get("evidence_text") or ""):
            entry["evidence_text"] = h.chunk_text

    return list(by_user.values())


def export_query_pool(item: dict, *, top_k: int = 50, seed: int | None = None) -> dict[str, Path]:
    qid = item["id"]
    plan = plan_from_benchmark(item)
    v1_hits, v2_hits = retrieve_both(plan, top_k=top_k)
    union = build_candidate_union(v1_hits, v2_hits)

    POOL_BLIND_DIR.mkdir(parents=True, exist_ok=True)
    POOL_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    blind_doc, manifest = build_blind_pool(qid, item["query"], union, seed=seed)

    blind_path = POOL_BLIND_DIR / f"{qid}.yaml"
    manifest_path = POOL_MANIFEST_DIR / f"{qid}.yaml"
    with open(blind_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(blind_doc, f, allow_unicode=True, sort_keys=False)
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, allow_unicode=True, sort_keys=False)

    (RUNS_DIR / "v1").mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "v2").mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / "v1" / f"{qid}.json", "w", encoding="utf-8") as f:
        json.dump([_hit_to_dict(h, "v1", i) for i, h in enumerate(v1_hits, 1)], f, indent=2)
    with open(RUNS_DIR / "v2" / f"{qid}.json", "w", encoding="utf-8") as f:
        json.dump([_hit_to_dict(h, "v2", i) for i, h in enumerate(v2_hits, 1)], f, indent=2)

    return {"blind": blind_path, "manifest": manifest_path}


def export_all_pools(items: list[dict], *, top_k: int = 50) -> list[dict]:
    results = []
    for item in items:
        if item.get("intent") == "count" or item.get("skip_labeling"):
            continue
        paths = export_query_pool(item, top_k=top_k)
        results.append({"query_id": item["id"], **{k: str(v) for k, v in paths.items()}})
    return results

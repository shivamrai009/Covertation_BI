"""Compare V1 vs V2 using human qrels only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.human_eval.metrics import QueryMetrics, compute_query_metrics, macro_metrics
from src.human_eval.paths import HUMAN_QRELS_PATH, REPORTS_DIR, RUNS_DIR
from src.human_eval.plans import plan_from_benchmark
from src.human_eval.pool_builder import retrieve_both
from src.human_eval.qrels import load_qrels
from src.human_eval.stats import compare_all_metrics
from src.retrieval_v2.contamination import contamination_rate


def _load_benchmark(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("queries") or data


def ranked_users_from_hits(hits: list) -> list[str]:
    return [h.user_id for h in hits if h.user_id]


def evaluate_system_on_qrels(
    items: list[dict],
    qrels: dict[str, dict[str, int]],
    system: str,
    *,
    use_cached_runs: bool = True,
) -> list[QueryMetrics]:
    rows: list[QueryMetrics] = []
    for item in items:
        qid = item["id"]
        if qid not in qrels or item.get("intent") == "count":
            continue
        qrel = qrels[qid]
        ranked: list[str] = []
        hits_proxy: list[dict] = []
        run_path = RUNS_DIR / system / f"{qid}.json"
        if use_cached_runs and run_path.exists():
            with open(run_path, encoding="utf-8") as f:
                run = json.load(f)
            ranked = [r["user_id"] for r in run if r.get("user_id")]
            hits_proxy = run[:10]
        else:
            plan = plan_from_benchmark(item)
            if system == "v1":
                from src.retrieval import retrieve as fn

                hits = fn(plan, top_k=50)
            else:
                from src.retrieval_v2.engine import retrieve_v2 as fn

                hits = fn(plan, top_k=50)
            ranked = ranked_users_from_hits(hits)
            hits_proxy = [
                {"contamination_flags": getattr(h, "contamination_flags", [])}
                for h in hits[:10]
            ]

        class _H:
            def __init__(self, flags):
                self.contamination_flags = flags

        contam = contamination_rate(
            [_H(x.get("contamination_flags") or []) for x in hits_proxy]
        )
        rows.append(
            compute_query_metrics(
                qid,
                system,
                ranked,
                qrel,
                contamination_rate=contam,
                language=item.get("language", "unknown"),
                topics=item.get("expected_topics"),
                category=item.get("category", ""),
            )
        )
    return rows


def run_comparison(
    benchmark_path: Path,
    qrels_path: Path | None = None,
    *,
    min_judged_queries: int = 1,
) -> dict[str, Any]:
    items = _load_benchmark(benchmark_path)
    qrels = load_qrels(qrels_path or HUMAN_QRELS_PATH)
    judged = [it for it in items if it["id"] in qrels and it.get("intent") != "count"]
    if len(judged) < min_judged_queries:
        return {
            "error": "insufficient_human_qrels",
            "message": f"Need human labels for >= {min_judged_queries} queries in {HUMAN_QRELS_PATH}",
            "judged_queries": len(judged),
            "total_benchmark": len(items),
        }

    v1_rows = evaluate_system_on_qrels(judged, qrels, "v1")
    v2_rows = evaluate_system_on_qrels(judged, qrels, "v2")

    by_lang_v1: dict[str, list] = {}
    by_lang_v2: dict[str, list] = {}
    by_topic_v1: dict[str, list] = {}
    by_topic_v2: dict[str, list] = {}

    for r in v1_rows:
        by_lang_v1.setdefault(r.language, []).append(r)
        for t in r.topics or ["none"]:
            by_topic_v1.setdefault(t, []).append(r)
    for r in v2_rows:
        by_lang_v2.setdefault(r.language, []).append(r)
        for t in r.topics or ["none"]:
            by_topic_v2.setdefault(t, []).append(r)

    v1_dicts = [
        {
            "query_id": r.query_id,
            "ndcg_at_10": r.ndcg_at_10,
            "mrr_at_10": r.mrr_at_10,
            "map_score": r.map_score,
            "recall_at_50": r.recall_at_50,
            "precision_at_10": r.precision_at_10,
            "evidence_relevance": r.evidence_relevance,
            "contamination_rate": r.contamination_rate,
        }
        for r in v1_rows
    ]
    v2_dicts = [{**d} for d in v1_dicts]
    for i, r in enumerate(v2_rows):
        v2_dicts[i] = {
            "query_id": r.query_id,
            "ndcg_at_10": r.ndcg_at_10,
            "mrr_at_10": r.mrr_at_10,
            "map_score": r.map_score,
            "recall_at_50": r.recall_at_50,
            "precision_at_10": r.precision_at_10,
            "evidence_relevance": r.evidence_relevance,
            "contamination_rate": r.contamination_rate,
        }

    stat_results = compare_all_metrics(v1_dicts, v2_dicts)

    report = {
        "n_judged_queries": len(judged),
        "v1_macro": macro_metrics(v1_rows),
        "v2_macro": macro_metrics(v2_rows),
        "per_query_v1": [r.__dict__ for r in v1_rows],
        "per_query_v2": [r.__dict__ for r in v2_rows],
        "statistical_tests": [s.__dict__ for s in stat_results],
        "by_language": {
            lang: {
                "v1": macro_metrics(by_lang_v1.get(lang, [])),
                "v2": macro_metrics(by_lang_v2.get(lang, [])),
            }
            for lang in sorted(set(by_lang_v1) | set(by_lang_v2))
        },
        "by_topic": {
            topic: {
                "v1": macro_metrics(by_topic_v1.get(topic, [])),
                "v2": macro_metrics(by_topic_v2.get(topic, [])),
            }
            for topic in sorted(set(by_topic_v1) | set(by_topic_v2))
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "v1_vs_v2_human.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = str(out)
    return report

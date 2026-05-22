#!/usr/bin/env python3
"""Generate retrieval error analysis report."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.error_analysis import analyze_query, worst_queries, write_error_report
from src.human_eval.paths import BENCHMARK_PATH, REPORTS_DIR
from src.human_eval.qrels import load_qrels
from src.human_eval.paths import HUMAN_QRELS_PATH


def main() -> None:
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        items = yaml.safe_load(f).get("queries") or []
    items_by_id = {q["id"]: q for q in items}
    qrels = load_qrels(HUMAN_QRELS_PATH)

    query_ids = [q["id"] for q in items if q.get("intent") != "count"][:30]
    path = write_error_report(query_ids, items_by_id)
    print(f"Wrote {path}")

    if qrels:
        from src.human_eval.compare import run_comparison

        rep = run_comparison(BENCHMARK_PATH, HUMAN_QRELS_PATH, min_judged_queries=1)
        if not rep.get("error"):
            worst = worst_queries(rep["per_query_v2"], metric="ndcg_at_10", system="v2", n=5)
            print("\nWorst V2 queries by NDCG@10 (human qrels):")
            for w in worst:
                print(f"  {w.get('query_id')}: NDCG={w.get('ndcg_at_10', 0):.3f}")

    for qid in query_ids[:5]:
        a = analyze_query(qid, filter_topics=items_by_id[qid].get("expected_topics"), qrel=qrels.get(qid))
        print(f"\n{qid}: flags={a['flag_counts']} FP@v2_top10={a['false_positives_top10_v2']}")


if __name__ == "__main__":
    main()

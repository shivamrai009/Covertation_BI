#!/usr/bin/env python3
"""
Evaluate retrieval: precision, recall, F1 @ TOP_K vs ground-truth users.

Ground truth = users with chunks matching golden expected_topics/lenders/sentiment
(SQL + user-line topic guard), same rules as production retrieval.

Usage:
  python scripts/run_eval.py              # oracle filters from golden_queries.yaml
  python scripts/run_eval.py --e2e        # full Gemini/heuristic planner per query
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TOP_K_CHUNKS, USE_RETRIEVAL_V2
from src.eval_metrics import EvalScores, evaluate_item, macro_average
from src.query_planner import plan_query


def _print_row(s: EvalScores) -> None:
    print(
        f"  {s.query_id:22}  P={s.precision:.3f}  R={s.recall:.3f}  F1={s.f1:.3f}  "
        f"NDCG={s.ndcg_at_10:.3f}  MRR={s.mrr_at_10:.3f}  R@50={s.recall_at_50:.3f}  "
        f"contam={s.contamination_rate:.2f}  qrel={s.qrel_source}  "
        f"TP={s.true_positives:2}  ret={s.retrieved:2}  gold={s.relevant:4}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval eval: P/R/F1")
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="Use live query planner (Gemini/heuristic) instead of oracle YAML filters",
    )
    args = parser.parse_args()

    eval_path = Path(__file__).parent.parent / "eval" / "golden_queries.yaml"
    with open(eval_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    items = [q for q in data["queries"] if q.get("intent") != "count"]
    planner_fn = plan_query if args.e2e else None
    mode = "end-to-end (planner + retrieval)" if args.e2e else "oracle (YAML filters + retrieval)"

    ret_label = "Hybrid V2" if USE_RETRIEVAL_V2 else "chunk V1"
    print("WARNING: Oracle SQL/topic gold is circular and favors V1. For science use:")
    print("  python scripts/eval_export_pools.py && eval_label → eval_merge_qrels → eval_compare_human.py")
    print(f"Eval mode: {mode} | retrieval: {ret_label}")
    print(f"Metrics @ K<={TOP_K_CHUNKS} (deduped users); IR @10/@50\n")
    print(f"{'id':22}  {'P':>5}  {'R':>5}  {'F1':>5}  NDCG  MRR  R@50  contam  qrel")
    print("-" * 78)

    scores: list[EvalScores] = []
    for item in items:
        s = evaluate_item(item, use_planner_fn=planner_fn)
        scores.append(s)
        _print_row(s)

    macro = macro_average(scores)
    print("-" * 78)
    print(
        f"Macro avg ({len(scores)} list queries):  "
        f"P={macro['precision']:.3f}  R={macro['recall']:.3f}  F1={macro['f1']:.3f}  "
        f"NDCG@10={macro['ndcg_at_10']:.3f}  MRR@10={macro['mrr_at_10']:.3f}  "
        f"Recall@50={macro['recall_at_50']:.3f}  contam={macro['contamination_rate']:.3f}"
    )

    count_items = [q for q in data["queries"] if q.get("intent") == "count"]
    if count_items:
        from src.eval_metrics import ground_truth_user_ids, _plan_from_golden
        from src.retrieval_bridge import count_users

        print(f"\nCount queries ({len(count_items)}) — P/R/F1 N/A; reporting SQL counts:")
        for item in count_items:
            plan = _plan_from_golden(item)
            rel = len(ground_truth_user_ids(plan))
            n = count_users(plan)
            print(f"  {item['id']}: SQL count={n}, gold_users={rel}")


if __name__ == "__main__":
    main()

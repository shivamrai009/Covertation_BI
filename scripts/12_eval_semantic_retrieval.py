#!/usr/bin/env python3
"""Evaluate pure semantic pipeline (MODE A) on eval/semantic_benchmark.yaml."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.semantic_eval import (
    evaluate_semantic_item,
    load_semantic_benchmark,
    macro_semantic_metrics,
)


def main() -> None:
    items = load_semantic_benchmark()
    print(f"Semantic retrieval eval ({len(items)} queries)\n")
    print(
        f"{'id':22}  {'P@10':>6}  {'R@50':>6}  {'ret':>4}  {'gold':>4}  {'TP':>3}  "
        f"zero  min  notes"
    )
    print("-" * 96)

    rows = []
    for item in items:
        row = evaluate_semantic_item(item)
        rows.append(row)
        z = "Y" if row.zero_hit else "N"
        min_flag = "Y" if row.min_results_ok else "N"
        print(
            f"{row.query_id:22}  {row.precision_at_10:6.3f}  {row.recall_at_50:6.3f}  "
            f"{row.retrieved:4}  {row.relevant:4}  {row.true_positives:3}  {z:4}  "
            f"{min_flag:3}  {row.route_reason[:28]}"
        )

    macro = macro_semantic_metrics(rows)
    print("-" * 96)
    print(
        f"Macro: P@10={macro.get('precision_at_10', 0):.3f}  "
        f"R@50={macro.get('recall_at_50', 0):.3f}  "
        f"zero_hit_rate={macro.get('zero_hit_rate', 0):.2f}  "
        f"min_pass={macro.get('min_results_pass_rate', 0):.2f}"
    )
    failed_min = [r.query_id for r in rows if not r.min_results_ok]
    if failed_min:
        print(f"Below min_results: {', '.join(failed_min)}")


if __name__ == "__main__":
    main()

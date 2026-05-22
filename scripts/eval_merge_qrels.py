#!/usr/bin/env python3
"""Merge annotator judgments into human_qrels_v2.yaml."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.paths import BENCHMARK_PATH, HUMAN_QRELS_PATH, JUDGMENTS_DIR
from src.human_eval.qrels import merge_all_queries, merge_judgments


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge human judgments → qrels")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--output", type=Path, default=HUMAN_QRELS_PATH)
    parser.add_argument("--strategy", choices=["majority", "mean_round", "max"], default="majority")
    args = parser.parse_args()

    with open(args.benchmark, encoding="utf-8") as f:
        items = yaml.safe_load(f).get("queries") or []
    query_ids = [q["id"] for q in items if q.get("intent") != "count"]

    judgment_files = list(JUDGMENTS_DIR.glob("*.yaml"))
    print(f"Found {len(judgment_files)} judgment files in {JUDGMENTS_DIR}")

    all_qrels = {}
    for qid in query_ids:
        merged, report = merge_judgments(qid, strategy=args.strategy)
        if merged:
            all_qrels[qid] = merged
            if report.get("disagreement_count"):
                print(f"  {qid}: {report['n_merged']} labels, {report['disagreement_count']} disagreements")

    from src.human_eval.qrels import save_qrels

    save_qrels(all_qrels, args.output, meta={"merge_strategy": args.strategy})
    print(f"\nWrote {len(all_qrels)} queries → {args.output}")


if __name__ == "__main__":
    main()

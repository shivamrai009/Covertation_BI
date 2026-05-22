#!/usr/bin/env python3
"""
Compare Chunk V1 vs Hybrid V2 using HUMAN qrels only.

Requires: eval/qrels/human_qrels_v2.yaml (from labeling + merge)
Optional: eval/runs/ from eval_export_pools.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.compare import run_comparison
from src.human_eval.paths import BENCHMARK_PATH, HUMAN_QRELS_PATH
from src.human_eval.stats import ComparisonResult


def _print_stat(s: ComparisonResult) -> None:
    sig = "YES" if s.significant_005 else "no"
    print(
        f"  {s.metric:22}  V1={s.v1_mean:.4f}  V2={s.v2_mean:.4f}  "
        f"Δ={s.delta_mean:+.4f}  CI=[{s.ci_low:+.4f},{s.ci_high:+.4f}]  "
        f"p={s.p_value:.4f}  sig@0.05={sig}  W/L/T={s.wins_v2}/{s.losses_v2}/{s.ties}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="V1 vs V2 human qrels comparison")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--qrels", type=Path, default=HUMAN_QRELS_PATH)
    parser.add_argument("--min-judged", type=int, default=3)
    args = parser.parse_args()

    report = run_comparison(args.benchmark, args.qrels, min_judged_queries=args.min_judged)
    if report.get("error"):
        print(f"ERROR: {report['message']}")
        print(f"Judged: {report.get('judged_queries', 0)} / {report.get('total_benchmark', '?')}")
        print("\nWorkflow:")
        print("  1. python scripts/eval_export_pools.py")
        print("  2. python scripts/eval_label_cli.py -a YOUR_NAME --all")
        print("  3. python scripts/eval_merge_qrels.py")
        print("  4. python scripts/eval_compare_human.py")
        sys.exit(1)

    print(f"\nHuman qrels comparison ({report['n_judged_queries']} queries)")
    print("\nMacro metrics:")
    for k, v in report["v1_macro"].items():
        v2 = report["v2_macro"].get(k, 0)
        print(f"  {k:22}  V1={v:.4f}  V2={v2:.4f}  Δ={v2 - v:+.4f}")

    print("\nStatistical tests (paired per query, bootstrap CI, Wilcoxon):")
    for s in report.get("statistical_tests", []):
        _print_stat(ComparisonResult(**s))

    v2_better = sum(1 for s in report["statistical_tests"] if s["delta_mean"] > 0 and s["metric"] != "contamination_rate")
    print(f"\nMetrics favoring V2 (higher better): {v2_better} / {len(report['statistical_tests'])}")
    print(f"Full report: {report.get('report_path')}")


if __name__ == "__main__":
    main()

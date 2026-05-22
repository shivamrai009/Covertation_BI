#!/usr/bin/env python3
"""Show human eval labeling progress."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.labeling import list_labelable_queries
from src.human_eval.paths import BENCHMARK_PATH, HUMAN_QRELS_PATH, JUDGMENTS_DIR
from src.human_eval.qrels import load_qrels


def main() -> None:
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        n_benchmark = len(yaml.safe_load(f).get("queries") or [])
    pools = list_labelable_queries()
    judgments = list(JUDGMENTS_DIR.glob("*.yaml"))
    qrels = load_qrels(HUMAN_QRELS_PATH)
    print(f"Benchmark queries: {n_benchmark}")
    print(f"Blind pools exported: {len(pools)}")
    print(f"Judgment files: {len(judgments)}")
    print(f"Merged qrels queries: {len(qrels)}")
    if pools and not qrels:
        print("\nNext: label → merge → compare")
        print("  streamlit run app/eval_label_app.py")


if __name__ == "__main__":
    main()

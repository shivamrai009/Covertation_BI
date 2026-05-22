#!/usr/bin/env python3
"""Export blind labeling pools (V1 ∪ V2 candidates) for benchmark queries."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.paths import BENCHMARK_PATH, GOLDEN_PATH
from src.human_eval.pool_builder import export_all_pools


def main() -> None:
    parser = argparse.ArgumentParser(description="Export blind eval pools")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--query", type=str, help="Single query id")
    args = parser.parse_args()

    path = args.benchmark if args.benchmark.exists() else GOLDEN_PATH
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    items = data.get("queries") or []
    if args.query:
        items = [q for q in items if q["id"] == args.query]

    print(f"Exporting pools from {path} ({len(items)} queries)...")
    results = export_all_pools(items, top_k=args.top_k)
    print(f"Exported {len(results)} blind pools → eval/pools/blind/")
    print(f"Manifests (admin only) → eval/pools/manifest/")
    print(f"Run traces → eval/runs/v1|v2/")


if __name__ == "__main__":
    main()

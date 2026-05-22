"""Evaluation artifact paths."""
from pathlib import Path

from src.config import PROJECT_ROOT

EVAL_ROOT = PROJECT_ROOT / "eval"
BENCHMARK_PATH = EVAL_ROOT / "benchmark_queries.yaml"
GOLDEN_PATH = EVAL_ROOT / "golden_queries.yaml"
QRELS_DIR = EVAL_ROOT / "qrels"
HUMAN_QRELS_PATH = QRELS_DIR / "human_qrels_v2.yaml"
GUIDELINES_PATH = QRELS_DIR / "annotation_guidelines.md"
POOL_DIR = EVAL_ROOT / "pools"
POOL_BLIND_DIR = POOL_DIR / "blind"
POOL_MANIFEST_DIR = POOL_DIR / "manifest"
JUDGMENTS_DIR = EVAL_ROOT / "judgments"
RUNS_DIR = EVAL_ROOT / "runs"
REPORTS_DIR = EVAL_ROOT / "reports"

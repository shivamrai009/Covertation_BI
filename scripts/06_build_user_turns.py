#!/usr/bin/env python3
"""Build user-turn index (SQLite + Chroma + BM25) for Hybrid Retrieval V2."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval_v2.index_user_turns import build_user_turns

if __name__ == "__main__":
    print(build_user_turns())

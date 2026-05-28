#!/usr/bin/env python3
"""
Re-index user turns into Chroma for the active EMBEDDING_BACKEND.

- EMBEDDING_BACKEND=e5    → collection user_turns_v1 (384-d, local E5)
- EMBEDDING_BACKEND=gemini → collection user_turns_gemini_v1 (768-d, Gemini API)

Rebuilds SQLite user_turns rows + Chroma vectors + BM25 cache.
Expect several minutes for ~4k turns when using Gemini (rate-limited batches).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def main() -> None:
    from src.config import (
        EMBEDDING_BACKEND,
        GEMINI_EMBEDDING_MODEL,
        chroma_user_turn_collection_name,
        embedding_dimension,
        gemini_api_key,
    )
    from src.retrieval_v2.index_user_turns import build_user_turns

    if EMBEDDING_BACKEND in ("gemini", "google") and not gemini_api_key():
        raise SystemExit("GEMINI_API_KEY is required when EMBEDDING_BACKEND=gemini")

    print("=== Chroma user-turn reindex ===")
    print(f"  EMBEDDING_BACKEND={EMBEDDING_BACKEND}")
    print(f"  collection={chroma_user_turn_collection_name()}")
    print(f"  dimensions={embedding_dimension()}")
    if EMBEDDING_BACKEND in ("gemini", "google"):
        print(f"  model={GEMINI_EMBEDDING_MODEL}")
        print("  (Gemini: small batches + retries; ~5–15 min for 4k turns)")

    stats = build_user_turns(recreate_chroma=True)
    print(stats)
    print("Done.")


if __name__ == "__main__":
    main()

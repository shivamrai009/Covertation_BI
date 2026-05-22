#!/usr/bin/env python3
"""Full pipeline: ingest → embed messages → chunk → index."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"


def run(script: str) -> None:
    print(f"\n>>> {script}")
    subprocess.check_call([str(PY), str(ROOT / "scripts" / script)])


if __name__ == "__main__":
    for s in ("01_ingest.py", "02_chunk.py", "03_index.py"):
        run(s)
    print("\n>>> Structured signals (analytical BI):")
    print("    python scripts/07_extract_signals.py")
    print("\n>>> Optional Hybrid Retrieval V2:")
    print("    python scripts/06_build_user_turns.py")
    print("    export USE_RETRIEVAL_V2=1")
    print("\nPipeline complete.")
    print("Tip: after editing config/topics.yaml run: python scripts/05_backfill_metadata.py")

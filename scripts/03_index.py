#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indexing import run_indexing

if __name__ == "__main__":
    print(run_indexing())

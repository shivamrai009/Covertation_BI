#!/usr/bin/env python3
"""Embed only missing messages (cached). Safe to rerun after new data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.message_embeddings import run_embed_all_messages

if __name__ == "__main__":
    print(run_embed_all_messages())

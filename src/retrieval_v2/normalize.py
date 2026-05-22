"""Text normalization for BM25 over Hinglish / Indic chat."""
from __future__ import annotations

import re
import unicodedata


def normalize_for_bm25(text: str) -> str:
    """Lowercase, NFKC, keep Indic letters; collapse whitespace."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[^\w\s\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF]+", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize_for_bm25(text: str) -> list[str]:
    norm = normalize_for_bm25(text)
    if not norm:
        return []
    return norm.split()

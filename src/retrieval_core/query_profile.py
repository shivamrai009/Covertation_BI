"""Query-type aware thresholds and retrieval strategy for semantic pipeline."""
from __future__ import annotations

import re
from typing import Any

from src.config import (
    GEMINI_BROAD_MIN_SIMILARITY,
    GEMINI_LENDER_MIN_SIMILARITY,
    GEMINI_MIN_SIMILARITY_THRESHOLD,
    MIN_SIMILARITY_THRESHOLD,
    embedding_uses_gemini,
)

_EXACT_PHRASE = re.compile(
    r'"[^"]{3,}"|\'[^\']{3,}\'|\bexact(?:ly)?\b|\bverbatim\b',
    re.I,
)
_LENDER_QUERY = re.compile(
    r"\b(sbi|hdfc|icici|axis|idfc|dmi|bajaj|lender|nbfc|bank)\b",
    re.I,
)
_FUNNEL = re.compile(
    r"\band\s+then\b|\bfollowed\s+by\b|\bthen\s+(asked|said|mentioned)\b|\bphir\b|\buske\s+baad\b",
    re.I,
)
_COMPARATIVE = re.compile(
    r"\b(top|most|least|compare|comparison|breakdown|rank|ranking)\b",
    re.I,
)


def detect_retrieval_profile(
    query: str,
    *,
    decomposition: dict | None = None,
    metadata_filters: dict | None = None,
) -> str:
    """
    broad_semantic | lender_specific | exact_phrase | funnel | comparative
    """
    q = query.lower().strip()
    decomposition = decomposition or {}
    metadata_filters = metadata_filters or {}
    lenders = metadata_filters.get("lenders") or []

    # Funnel must be explicit temporal/sequential intent.
    if _FUNNEL.search(q):
        return "funnel"
    if _COMPARATIVE.search(q):
        return "comparative"
    if _EXACT_PHRASE.search(query):
        return "exact_phrase"
    intent = decomposition.get("intent") or {}
    if lenders or _LENDER_QUERY.search(q):
        if intent.get("product"):
            return "lender_product"
        return "lender_specific"

    if intent.get("product"):
        return "broad_semantic"

    sub_count = len(decomposition.get("sub_queries") or [])
    if sub_count >= 2:
        return "broad_semantic"

    return "broad_semantic"


def default_fusion_mode(profile: str) -> str:
    """Soft weighted union except explicit multi-step funnels."""
    return "conjunctive" if profile == "funnel" else "union"


def similarity_floor_for_profile(profile: str) -> float:
    """Per-hit / search floors — lower for broad semantic recall."""
    if embedding_uses_gemini():
        floors = {
            "broad_semantic": GEMINI_BROAD_MIN_SIMILARITY,
            "lender_specific": GEMINI_LENDER_MIN_SIMILARITY,
            "lender_product": max(GEMINI_LENDER_MIN_SIMILARITY, GEMINI_BROAD_MIN_SIMILARITY),
            "exact_phrase": GEMINI_LENDER_MIN_SIMILARITY,
            "funnel": GEMINI_MIN_SIMILARITY_THRESHOLD,
            "comparative": GEMINI_BROAD_MIN_SIMILARITY,
        }
        return floors.get(profile, GEMINI_BROAD_MIN_SIMILARITY)

    floors = {
        "broad_semantic": 0.62,
        "lender_specific": MIN_SIMILARITY_THRESHOLD,
        "lender_product": MIN_SIMILARITY_THRESHOLD,
        "exact_phrase": MIN_SIMILARITY_THRESHOLD,
        "funnel": MIN_SIMILARITY_THRESHOLD,
        "comparative": 0.65,
    }
    return floors.get(profile, MIN_SIMILARITY_THRESHOLD)


def fusion_score_floor_for_profile(profile: str) -> float:
    """Minimum weighted fusion score to keep a user (union mode)."""
    if embedding_uses_gemini():
        floors = {
            "broad_semantic": 0.28,
            "lender_specific": 0.32,
            "lender_product": 0.34,
            "exact_phrase": 0.38,
            "funnel": 0.45,
            "comparative": 0.30,
        }
        return floors.get(profile, 0.30)
    return {
        "broad_semantic": 0.32,
        "lender_specific": 0.42,
        "lender_product": 0.44,
        "exact_phrase": 0.45,
        "funnel": 0.50,
        "comparative": 0.35,
    }.get(profile, 0.35)


def staged_search_delta(profile: str) -> float:
    """How far below global floor to retrieve before rerank."""
    if profile in ("broad_semantic", "comparative"):
        return 0.12
    if profile in ("lender_specific", "lender_product"):
        return 0.08
    return 0.10

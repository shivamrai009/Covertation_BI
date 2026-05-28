"""Expand analyst phrasing into search-friendly phrases (local rules, no extra API)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from src.config import CONFIG_DIR
from src.intent.classify_intent import classify_intent
from src.intent.taxonomy import load_intent_taxonomy

_EXPANSIONS_PATH = CONFIG_DIR / "intent_expansions.yaml"


@lru_cache(maxsize=1)
def _load_expansions() -> dict[str, list[str]]:
    if not _EXPANSIONS_PATH.exists():
        return {}
    with open(_EXPANSIONS_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {str(k): list(v or []) for k, v in raw.items()}


def _phrases_for_intent(product: str | None) -> list[str]:
    if not product:
        return []
    products = load_intent_taxonomy().get("products") or {}
    cfg = products.get(product) or {}
    patterns = list(cfg.get("patterns") or [])
    extra = _load_expansions().get(product, [])
    return list(dict.fromkeys(patterns + extra))[:8]


def rewrite_query(query: str, decomposition: dict | None = None) -> dict:
    """
    Returns rewrite payload consumed by semantic_pipeline:
      - enriched_query: string passed to decomposer
      - search_phrases: extra sub-query seeds
      - intent: IntentResult as dict
    """
    intent = classify_intent(query, decomposition)
    phrases = _phrases_for_intent(intent.product)

    ql = query.lower()
    if intent.product == "EMAIL_DRAFTING" or re.search(
        r"\b(draft|email|mail|agent)\b", ql
    ):
        phrases.extend(
            _load_expansions().get(
                "EMAIL_DRAFTING",
                [
                    "please draft email",
                    "send mail to agent",
                    "grievance email",
                    "reminder email",
                ],
            )
        )

    phrases = list(dict.fromkeys(p for p in phrases if p))[:10]
    enriched = query
    if phrases and intent.product:
        hint = "; ".join(phrases[:4])
        enriched = f"{query}\n\nRelated customer phrases: {hint}"

    return {
        "original_query": query,
        "enriched_query": enriched,
        "search_phrases": phrases,
        "intent": {
            "product": intent.product,
            "topics": intent.topics,
            "confidence": intent.confidence,
            "source": intent.source,
        },
    }

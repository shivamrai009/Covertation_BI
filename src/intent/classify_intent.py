"""Rule-based product/intent classification before retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.intent.taxonomy import load_intent_taxonomy, product_topics
from src.metadata import detect_topics_regex


@dataclass
class IntentResult:
    product: str | None = None
    topics: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "none"


def _match_product_patterns(query: str) -> tuple[str | None, float]:
    q = query.lower()
    products = load_intent_taxonomy().get("products") or {}
    best: tuple[str | None, float] = (None, 0.0)
    for product_id, cfg in products.items():
        for pat in cfg.get("patterns") or []:
            p = str(pat).lower()
            if re.search(r"\b" + re.escape(p) + r"\b", q) or p in q:
                score = min(1.0, 0.55 + len(p) / 40.0)
                if score > best[1]:
                    best = (product_id, score)
    return best


def classify_intent(query: str, decomposition: dict | None = None) -> IntentResult:
    """
    Classify query into product intent + topic filters for SQL cohort narrowing.
    """
    decomposition = decomposition or {}
    entities = decomposition.get("entities") or {}
    entity_topics = [str(t).strip() for t in (entities.get("topics") or []) if str(t).strip()]

    product, conf = _match_product_patterns(query)
    topics: list[str] = []

    if product:
        topics.extend(product_topics(product))
        if entity_topics:
            topics = list(dict.fromkeys(entity_topics + topics))
        else:
            topics = list(dict.fromkeys(topics))
        return IntentResult(
            product=product,
            topics=topics,
            confidence=conf,
            source="pattern",
        )

    regex_topics = detect_topics_regex(query)
    if regex_topics:
        return IntentResult(
            product=None,
            topics=list(dict.fromkeys(entity_topics + regex_topics)),
            confidence=0.5,
            source="topics_yaml",
        )

    if entity_topics:
        return IntentResult(
            product=None,
            topics=entity_topics,
            confidence=0.4,
            source="decomposer",
        )

    return IntentResult()

"""Query intent / product classification."""

from src.intent.classify_intent import IntentResult, classify_intent
from src.intent.taxonomy import load_intent_taxonomy, product_topics

__all__ = [
    "IntentResult",
    "classify_intent",
    "load_intent_taxonomy",
    "product_topics",
]

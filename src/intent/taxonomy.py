"""Load intent taxonomy from config/intents.yaml."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from src.config import CONFIG_DIR

_INTENTS_PATH = CONFIG_DIR / "intents.yaml"


@lru_cache(maxsize=1)
def load_intent_taxonomy() -> dict:
    if not _INTENTS_PATH.exists():
        return {"products": {}}
    with open(_INTENTS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {"products": {}}


def product_topics(product_id: str) -> list[str]:
    products = load_intent_taxonomy().get("products") or {}
    cfg = products.get(product_id) or {}
    return list(cfg.get("topics") or [])


def valid_topic_keys(topics: list[str] | None) -> list[str]:
    """Keep only topics.yaml keys (ignore free-form decomposer tokens like 'loan')."""
    from src.metadata import load_taxonomy

    known = set((load_taxonomy().get("topics") or {}).keys())
    return [str(t).strip() for t in (topics or []) if str(t).strip() in known]

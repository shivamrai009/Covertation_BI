"""Multilingual finance synonym sub-queries for soft union fusion."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from src.config import CONFIG_DIR

_EXPANSIONS_PATH = CONFIG_DIR / "intent_expansions.yaml"

# Cross-product phrases that should match each other in turns (not only in query)
_SEMANTIC_EQUIVALENCE: dict[str, list[str]] = {
    "HOME_LOAN": [
        "home loan",
        "housing loan",
        "mortgage",
        "mortgage financing",
        "house loan",
        "property loan",
        "ghar loan",
        "housing finance",
    ],
    "EMI_SUPPORT": [
        "emi",
        "installment",
        "monthly payment",
        "emi due",
        "emi bounce",
    ],
    "CREDIT_SCORE": [
        "credit score",
        "cibil",
        "credit report",
        "experian",
        "equifax",
        "crif",
    ],
    "SETTLEMENT": [
        "settlement",
        "settle loan",
        "one time settlement",
        "ots",
    ],
    "HEALTH_INSURANCE": [
        "health insurance",
        "medical insurance",
        "mediclaim",
        "health policy",
        "medical policy",
        "health cover",
        "hospitalization",
    ],
}


@lru_cache(maxsize=1)
def _load_yaml_expansions() -> dict[str, list[str]]:
    if not _EXPANSIONS_PATH.exists():
        return {}
    with open(_EXPANSIONS_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {str(k): [str(p) for p in (v or [])] for k, v in raw.items()}


def phrases_for_product(product: str | None) -> list[str]:
    if not product:
        return []
    yaml_phrases = _load_yaml_expansions().get(product, [])
    equiv = _SEMANTIC_EQUIVALENCE.get(product, [])
    return list(dict.fromkeys(equiv + yaml_phrases))


def is_product_bearing_subquery(text: str, product: str | None) -> bool:
    """True if sub-query text carries product intent (not lender-only)."""
    if not product:
        return False
    lower = (text or "").lower().strip()
    if not lower:
        return False
    for phrase in phrases_for_product(product):
        pl = phrase.lower().strip()
        if len(pl) >= 3 and pl in lower:
            return True
    from src.intent.taxonomy import load_intent_taxonomy

    cfg = (load_intent_taxonomy().get("products") or {}).get(product) or {}
    for pat in cfg.get("patterns") or []:
        pl = str(pat).lower().strip()
        if len(pl) >= 3 and pl in lower:
            return True
    return False


def augment_sub_queries(
    decomposition: dict,
    query: str,
    *,
    max_extra: int = 4,
    extra_weight: float = 0.07,
) -> dict:
    """
    Add low-weight paraphrase sub-queries so union fusion can match
    mortgage / home loan / housing loan in different user turns.
    """
    intent = decomposition.get("intent") or {}
    product = intent.get("product")
    phrases = phrases_for_product(product)
    if not phrases:
        return decomposition

    sub_queries = list(decomposition.get("sub_queries") or [])
    if not sub_queries:
        return decomposition

    existing = {str(sq.get("query") or "").lower().strip() for sq in sub_queries}
    ql = query.lower()
    next_id = max(int(sq.get("id") or 0) for sq in sub_queries) + 1
    added = 0

    for phrase in phrases:
        if added >= max_extra:
            break
        pl = phrase.lower().strip()
        if not pl or pl in existing:
            continue
        if pl in ql:
            continue
        sub_queries.append(
            {
                "id": next_id,
                "query": phrase,
                "weight": extra_weight,
                "dimension": "synonym_expansion",
            }
        )
        existing.add(pl)
        next_id += 1
        added += 1

    if added == 0:
        return decomposition

    total = sum(float(sq.get("weight") or 0) for sq in sub_queries)
    if total > 0:
        for sq in sub_queries:
            sq["weight"] = float(sq.get("weight") or 0) / total

    out = dict(decomposition)
    out["sub_queries"] = sub_queries
    out["synonym_expansion_count"] = added
    return out

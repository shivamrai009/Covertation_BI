"""Canonical lender IDs, alias expansion, and dataset presence checks."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from src.config import CONFIG_DIR, DB_PATH

_ALIASES_PATH = CONFIG_DIR / "lender_aliases.yaml"
_KNOWN_LENDERS_DB_CACHE: set[str] | None = None


@lru_cache(maxsize=1)
def _load_alias_map() -> dict[str, list[str]]:
    if not _ALIASES_PATH.exists():
        return {}
    with open(_ALIASES_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    out: dict[str, list[str]] = {}
    for canonical, aliases in raw.items():
        terms = [str(canonical).strip()]
        for a in aliases or []:
            s = str(a).strip()
            if s:
                terms.append(s)
        out[str(canonical).strip()] = list(dict.fromkeys(terms))
    return out


def canonical_lenders() -> list[str]:
    return sorted(_load_alias_map().keys())


def expand_lender_sql_patterns(canonical: str) -> list[str]:
    """Terms for SQLite LIKE pre-filter (canonical + aliases)."""
    m = _load_alias_map()
    return list(m.get(canonical, [canonical]))


def normalize_lender_token(token: str) -> str | None:
    """Map a single mention to canonical lender ID, or None."""
    t = (token or "").strip()
    if not t:
        return None
    tl = t.lower()
    for canonical, aliases in _load_alias_map().items():
        for alias in aliases:
            al = alias.lower()
            if tl == al or tl == canonical.lower():
                return canonical
            if len(al) >= 3 and (al in tl or tl in al):
                return canonical
    return None


def normalize_lender_mentions(text: str) -> list[str]:
    """Detect lenders in free text via alias table (longest match first)."""
    if not text or not text.strip():
        return []
    lower = text.lower()
    found: list[str] = []
    for canonical, aliases in sorted(
        _load_alias_map().items(), key=lambda x: -max(len(a) for a in x[1])
    ):
        for alias in sorted(aliases, key=len, reverse=True):
            al = alias.lower()
            if len(al) < 2:
                continue
            if re.search(r"\b" + re.escape(al) + r"\b", lower) or al in lower:
                if canonical not in found:
                    found.append(canonical)
                break
    return found


def normalize_lenders_list(names: list[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        c = normalize_lender_token(name)
        if c and c not in out:
            out.append(c)
    return out


def get_known_lenders_from_db() -> set[str]:
    """Distinct lender tokens stored in chunks (cached per process)."""
    global _KNOWN_LENDERS_DB_CACHE
    if _KNOWN_LENDERS_DB_CACHE is not None:
        return _KNOWN_LENDERS_DB_CACHE

    import sqlite3

    known: set[str] = set()
    conn = sqlite3.connect(str(DB_PATH))
    try:
        rows = conn.execute(
            "SELECT DISTINCT lenders FROM chunks "
            "WHERE lenders IS NOT NULL AND lenders != '' AND lenders != '[]'"
        ).fetchall()
        for (val,) in rows:
            for lender in str(val or "").split(","):
                s = lender.strip().lower()
                if s:
                    known.add(s)
    finally:
        conn.close()

    _KNOWN_LENDERS_DB_CACHE = known
    return _KNOWN_LENDERS_DB_CACHE


def is_known_lender_in_dataset(canonical: str) -> bool:
    """True if canonical lender or any alias appears in stored metadata."""
    db_tokens = get_known_lenders_from_db()
    if not db_tokens:
        return False
    patterns = [p.lower() for p in expand_lender_sql_patterns(canonical)]
    patterns.append(canonical.lower())
    for pat in patterns:
        for tok in db_tokens:
            if pat in tok or tok in pat:
                return True
    return False


def financial_domain_pattern() -> re.Pattern:
    """Regex of financial terms + all lender aliases for vague-query gate."""
    base = (
        r"\b(loan|credit|emi|bank|lender|score|cibil|payment|interest|account|"
        r"debt|settlement|noc|card|home|personal|mortgage|finance|borrow|repay|"
        r"overdue|dpd|draft|drafting|email|e-mail|mail|mails|complaint|grievance|"
        r"agent|customer|support|"
        r"lena|chahiye|pareshan|dikkat|mushkil|rupee|rs\.?)\b"
    )
    alias_bits: list[str] = []
    for _canonical, aliases in _load_alias_map().items():
        for alias in aliases:
            al = re.escape(alias.lower())
            if len(al) >= 2:
                alias_bits.append(al)
    if alias_bits:
        return re.compile(base + "|" + "|".join(alias_bits), re.IGNORECASE)
    return re.compile(base, re.IGNORECASE)

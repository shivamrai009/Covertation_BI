"""NL patterns for query classification."""
from __future__ import annotations

import re

COUNT_RE = re.compile(
    r"\b(how many|count of|number of|total users|how much users)\b",
    re.I,
)
DISCOVERY_RE = re.compile(
    r"\b(find|list|show|users? (asking|discussing|mentioning)|who (is|are))\b",
    re.I,
)
TREND_RE = re.compile(
    r"\b(trend|increased|decreased|over time|after march|last \d+ days|week over week)\b",
    re.I,
)
REOPEN_RE = re.compile(
    r"(?:more than|over|>\s*|at least)\s*(\d+)\s+reopen",
    re.I,
)
DELTA_DROP_RE = re.compile(
    r"(?:dropped|fell|decreased)\s+by\s+(?:more than|over|>\s*)?(\d+)",
    re.I,
)
USER_ID_RE = re.compile(r"\buser[_\s-]?id\s*[:=]?\s*([a-f0-9-]{8,})\b", re.I)
SATISFACTION_RE = re.compile(
    r"\b(felt good|feel good|feeling good|feeling better|satisfied|very helpful|"
    r"thank you|thanks for|thank u|thanku|thanks a lot|issue resolved|problem solved|"
    r"happy with|grateful|appreciate your help)\b",
    re.I,
)


def is_count_query(q: str) -> bool:
    return bool(COUNT_RE.search(q))


def is_discovery_query(q: str) -> bool:
    return bool(DISCOVERY_RE.search(q))


def is_trend_query(q: str) -> bool:
    return bool(TREND_RE.search(q))


def parse_behavioral_filter(q: str) -> dict | None:
    m = REOPEN_RE.search(q)
    if m:
        return {"metric": "reopen_count", "operator": "gt", "value": float(m.group(1))}
    return None


def parse_delta_filter(q: str) -> dict | None:
    m = DELTA_DROP_RE.search(q)
    if m and re.search(r"score", q, re.I):
        return {"metric": "credit_score_delta", "operator": "gt", "value": float(m.group(1))}
    return None


def parse_user_id(q: str) -> str | None:
    m = USER_ID_RE.search(q)
    return m.group(1) if m else None


def is_satisfaction_query(q: str) -> bool:
    return bool(SATISFACTION_RE.search(q))

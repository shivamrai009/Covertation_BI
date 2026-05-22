"""Parse structured metric constraints from NL."""
from __future__ import annotations

import re

from src.analytics.types import MetricFilter

CREDIT_RE = re.compile(r"credit\s*score|cibil\s*score|cibil", re.I)
METRIC_LT = re.compile(
    r"(?:credit\s*score|cibil)\s*(?:is\s+)?(?:less\s+than|below|under|<)\s*(\d{2,4})",
    re.I,
)
METRIC_GT = re.compile(
    r"(?:credit\s*score|cibil)\s*(?:is\s+)?(?:greater\s+than|above|over|>)\s*(\d{2,4})",
    re.I,
)
OP_PATTERNS = [
    (re.compile(r"(?:less\s+than|below|under|<)\s*(\d{2,4})", re.I), "lt"),
    (re.compile(r"(?:greater\s+than|above|over|>)\s*(\d{2,4})", re.I), "gt"),
    (re.compile(r"(?:at\s+most|<=)\s*(\d{2,4})", re.I), "lte"),
    (re.compile(r"(?:at\s+least|>=)\s*(\d{2,4})", re.I), "gte"),
]


def _parse_credit(q: str) -> list[MetricFilter]:
    if not CREDIT_RE.search(q):
        return []
    m = METRIC_LT.search(q)
    if m:
        return [MetricFilter("credit_score", "lt", float(m.group(1)))]
    m = METRIC_GT.search(q)
    if m:
        return [MetricFilter("credit_score", "gt", float(m.group(1)))]
    for pat, op in OP_PATTERNS:
        m = pat.search(q)
        if m:
            v = float(m.group(1))
            if 200 <= v <= 950:
                return [MetricFilter("credit_score", op, v)]
    return []


def parse_metric_filters(q: str) -> list[MetricFilter]:
    return _parse_credit(q)


def describe_filters(filters: list[MetricFilter]) -> str:
    if not filters:
        return ""
    f = filters[0]
    sym = {"lt": "<", "lte": "≤", "gt": ">", "gte": "≥", "eq": "="}
    return f"{f.metric} {sym.get(f.operator, f.operator)} {int(f.value)}"

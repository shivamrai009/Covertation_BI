"""Rule-based behavioral signals from user text (no LLM)."""
from __future__ import annotations

import re
from typing import Iterable

_ESCALATION = re.compile(
    r"legal|court|lawyer|rbi|ombudsman|police|consumer forum|case file|sue",
    re.I,
)
_FRUSTRATION = re.compile(
    r"frustrat|angry|threat|harass|pathetic|worst|cheat|fraud|scam|idiot",
    re.I,
)
_REOPEN = re.compile(r"reopen|ticket id|still not resolved|again and again|same issue", re.I)


def extract_signals(text: str, topics: Iterable[str], sentiment: str) -> list[str]:
    signals: list[str] = []
    tset = set(topics)
    if sentiment == "negative" or _FRUSTRATION.search(text):
        signals.append("negative_sentiment")
    if "legal_escalation" in tset or _ESCALATION.search(text):
        signals.append("escalation_risk")
    if "harassment" in tset:
        signals.append("harassment_reported")
    if "reopen_issue" in tset or _REOPEN.search(text):
        signals.append("repeat_or_reopen")
    if "emi_payment" in tset and re.search(r"double|twice|failed|bounce", text, re.I):
        signals.append("payment_issue")
    return signals


def risk_level(signals: list[str]) -> str:
    if "escalation_risk" in signals or "harassment_reported" in signals:
        return "high"
    if "negative_sentiment" in signals or "repeat_or_reopen" in signals:
        return "medium"
    return "low"

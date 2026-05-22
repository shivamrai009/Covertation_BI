"""Extract asserted credit/CIBIL scores from user messages (not goals/aspirations)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

SCORE_MIN, SCORE_MAX = 300, 900

GOAL_MARKERS = (
    "kaise hoga",
    "kaise badh",
    "how can i",
    "how to increase",
    "increase my",
    "improve",
    "badhega",
    "badhana",
    "target",
    "goal",
    "venam",
    "चाहिए",
    "chahiye",
    "want to reach",
    "reach 8",
)

ASSERT_PATTERNS = [
    re.compile(
        r"(?:credit\s*score|cibil(?:\s*score)?)\s*(?:is|of|about|around|at|hai|है|ho\s+gaya|gaya)?\s*(\d{3})",
        re.I,
    ),
    re.compile(r"(\d{3})\s*(?:credit\s*score|cibil(?:\s*score)?)", re.I),
    re.compile(
        r"(?:mera\s+)?(?:credit\s*)?score\s*(?:is|hai|है|ho\s+gaya|gaya)?\s*(\d{3})",
        re.I,
    ),
    re.compile(r"score\s*(?:is|hai|है)\s*(\d{3})", re.I),
    re.compile(r"(\d{3})\s*se\s*(\d{3})\s*(?:ho\s+)?gaya", re.I),  # 450 se 720
]

CONTEXT_RE = re.compile(r"score|cibil|credit", re.I)


@dataclass
class CreditScoreMention:
    score: int
    old_score: int | None = None
    confidence: float = 0.9
    is_goal: bool = False


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def _is_goal_context(text: str, value: int) -> bool:
    low = text.lower()
    if any(m in low for m in GOAL_MARKERS):
        return True
    if f"{value}+" in low or f"{value} +" in low:
        return True
    if re.search(rf"\b{value}\s*\+", low):
        return True
    return False


def extract_credit_scores(text: str) -> list[CreditScoreMention]:
    """Return zero or more score mentions from one message."""
    text = _norm(text)
    if not CONTEXT_RE.search(text):
        return []

    out: list[CreditScoreMention] = []
    seen: set[int] = set()

    m = re.search(r"(\d{3})\s*se\s*(\d{3})\s*(?:ho\s+)?gaya", text, re.I)
    if m:
        old_v, new_v = int(m.group(1)), int(m.group(2))
        if SCORE_MIN <= old_v <= SCORE_MAX and SCORE_MIN <= new_v <= SCORE_MAX:
            out.append(
                CreditScoreMention(score=new_v, old_score=old_v, confidence=0.95, is_goal=False)
            )
            seen.add(new_v)
            return out

    for pat in ASSERT_PATTERNS[:4]:
        for m in pat.finditer(text):
            v = int(m.group(1))
            if v not in range(SCORE_MIN, SCORE_MAX + 1) or v in seen:
                continue
            goal = _is_goal_context(text, v)
            conf = 0.55 if goal else 0.92
            if "tell me about my" in text.lower() and v in range(500, 900):
                conf = 0.98
            if re.search(rf"\b{v}\s*credit\s*score", text, re.I):
                conf = max(conf, 0.97)
            if re.search(rf"credit\s*score\s*.*\b{v}\b", text, re.I):
                conf = max(conf, 0.97)
            if "why is my" in text.lower() and v < 600:
                conf = 0.98
            out.append(CreditScoreMention(score=v, confidence=conf, is_goal=goal))
            seen.add(v)

    # Bare number near score word within window
    if not out:
        for m in re.finditer(r"\b([3-9]\d{2})\b", text):
            v = int(m.group(1))
            if v not in range(SCORE_MIN, SCORE_MAX + 1) or v in seen:
                continue
            start = max(0, m.start() - 40)
            window = text[start : m.end() + 40].lower()
            if not CONTEXT_RE.search(window):
                continue
            goal = _is_goal_context(text, v)
            out.append(CreditScoreMention(score=v, confidence=0.7 if goal else 0.85, is_goal=goal))
            seen.add(v)

    return [x for x in out if not x.is_goal and x.confidence >= 0.75]

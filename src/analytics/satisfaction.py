"""Users expressing positive/negative sentiment in messages (lexicon match)."""
from __future__ import annotations

import re

from src.db import db_session
from src.plan_types import QueryPlan
from src.retrieval import RetrievedChunk

POSITIVE_LEXICON = [
    # English
    "happy",
    "satisfied",
    "resolved",
    "great",
    "excellent",
    "helpful",
    "thanks",
    "thank you",
    "appreciate",
    "good service",
    "sorted",
    # Hinglish
    "khush",
    "accha laga",
    "bahut accha",
    "shukriya",
    "theek ho gaya",
    "mast",
    "badiya",
    "helpful tha",
    "bahut helpful",
    "done kar diya",
    # Hindi script
    "खुश",
    "अच्छा लगा",
    "शुक्रिया",
    "बहुत अच्छा",
    "धन्यवाद",
    # Telugu
    "సంతోషం",
    "చాలా మంచిది",
    "సహాయకరంగా",
]

NEGATIVE_LEXICON = [
    # English
    "angry",
    "frustrated",
    "unhappy",
    "worst",
    "useless",
    "pathetic",
    # Hinglish
    "pareshan",
    "gussa",
    "bura laga",
    "bekar",
    "bakwas",
    "koi help nahi",
    "dara",
    "dhamki",
    # Hindi script
    "परेशान",
    "गुस्सा",
    "बुरा लगा",
    "बेकार",
    "धमकी",
    # Telugu
    "కోపంగా",
    "నిరాశగా",
]

_ASSIST_RE = re.compile(r"assist|support|help|answered|resolved|agent", re.I)
_POS_PATTERNS = [re.compile(re.escape(t), re.IGNORECASE) for t in POSITIVE_LEXICON]
_NEG_PATTERNS = [re.compile(re.escape(t), re.IGNORECASE) for t in NEGATIVE_LEXICON]

SATISFACTION_FALLBACK_INSIGHT = (
    "No exact sentiment phrase match — showing semantically similar conversations"
)

VAGUE_QUERY_HINT = (
    "This query is broad — results are semantic similarity matches. "
    "Add a product (e.g. home loan), lender (e.g. HDFC), or date range to narrow results."
)


def query_mentions_sentiment(query: str) -> bool:
    text = query or ""
    return any(p.search(text) for p in _POS_PATTERNS) or any(p.search(text) for p in _NEG_PATTERNS)


def detect_query_polarity(query: str, plan: QueryPlan | None = None) -> str | None:
    sentiment = ((plan.filters or {}).get("sentiment_proxy") if plan else None) or ""
    if sentiment in ("positive", "negative"):
        return sentiment

    text = query or ""
    pos = any(p.search(text) for p in _POS_PATTERNS)
    neg = any(p.search(text) for p in _NEG_PATTERNS)
    if neg and not pos:
        return "negative"
    if pos and not neg:
        return "positive"
    if pos and neg:
        return "negative"
    return None


def _text_matches_lexicon(text: str, polarity: str) -> bool:
    patterns = _POS_PATTERNS if polarity == "positive" else _NEG_PATTERNS
    return any(p.search(text) for p in patterns)


def execute_satisfaction(
    query: str,
    plan: QueryPlan | None = None,
    *,
    limit: int = 5000,
) -> tuple[list[RetrievedChunk], int, str]:
    polarity = detect_query_polarity(query, plan)
    if not polarity:
        return [], 0, "message_text ~ sentiment patterns (no polarity)"
    qlow = query.lower()
    want_assist = polarity == "positive" and bool(_ASSIST_RE.search(qlow))

    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT message_id, user_id, conversation_id, timestamp, text
            FROM messages WHERE sender = 'user'
            ORDER BY timestamp DESC
            """
        ).fetchall()

    seen: set[str] = set()
    hits: list[RetrievedChunk] = []
    for row in rows:
        text = row["text"] or ""
        if not _text_matches_lexicon(text, polarity):
            continue
        if want_assist:
            has_assist_ctx = bool(_ASSIST_RE.search(text))
            is_thanks = bool(re.search(r"\bthank", text, re.I))
            if not has_assist_ctx and not is_thanks:
                continue
            if is_thanks and not has_assist_ctx and len(text) > 400:
                continue
        uid = row["user_id"]
        if uid in seen:
            continue
        seen.add(uid)
        hits.append(
            RetrievedChunk(
                chunk_id=row["message_id"],
                user_id=uid,
                conversation_id=row["conversation_id"],
                start_ts=row["timestamp"],
                chunk_text=text[:500],
                topics="",
                lenders="",
                sentiment_proxy=polarity,
                score=1.0,
                vector_score=0.0,
                metadata_score=1.0,
            )
        )
        if len(hits) >= limit:
            break

    label = f"message_text ~ {polarity} sentiment patterns"
    return hits, len(hits), label

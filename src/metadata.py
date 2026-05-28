"""Keyword metadata from config/topics.yaml — backfill without re-embedding."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import yaml

from src.config import TOPICS_CONFIG, USE_TOPIC_EMBEDDINGS
from src.topic_classifier import detect_topics_embedding, load_topic_prototypes

_compiled_topics: dict[str, list[re.Pattern]] = {}
_compiled_lenders: dict[str, list[re.Pattern]] = {}
_compiled_negative: list[re.Pattern] = []
_compiled_positive: list[re.Pattern] = []
_config_version: int = 0

def _literal_to_regex(term: str) -> re.Pattern:
    """Plain phrase → case-insensitive regex (supports Unicode)."""
    escaped = re.escape(term.strip().lower())
    return re.compile(escaped, re.IGNORECASE)


def _topic_terms(cfg) -> list[str]:
    if isinstance(cfg, dict):
        return list(cfg.get("patterns") or []) + list(cfg.get("script_patterns") or [])
    return list(cfg) if cfg else []


def topic_keyword_terms(cfg) -> list[str]:
    """Plain list or {patterns, script_patterns} entry from topics.yaml."""
    return _topic_terms(cfg)


def load_taxonomy(path: Path | None = None) -> dict:
    global _compiled_topics, _compiled_lenders, _compiled_negative, _compiled_positive, _config_version
    path = path or TOPICS_CONFIG
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    _config_version = int(data.get("version", 1))
    if USE_TOPIC_EMBEDDINGS:
        load_topic_prototypes(path)
    _compiled_topics = {}
    for topic, cfg in (data.get("topics") or {}).items():
        terms = _topic_terms(cfg)
        _compiled_topics[topic] = [_literal_to_regex(t) for t in terms]
    _compiled_lenders = {
        lender: [_literal_to_regex(t) for t in terms]
        for lender, terms in (data.get("lenders") or {}).items()
    }
    _compiled_negative = [
        _literal_to_regex(t) for t in (data.get("negative_sentiment") or [])
    ]
    _compiled_positive = [
        _literal_to_regex(t) for t in (data.get("positive_sentiment") or [])
    ]
    return data


def taxonomy_version() -> int:
    if not _compiled_topics:
        load_taxonomy()
    return _config_version


def extract_user_text(chunk_text: str) -> str:
    """Pull only [user] lines from stored chunk_text."""
    parts: list[str] = []
    for line in chunk_text.split("\n"):
        if line.startswith("[user]"):
            parts.append(line.split(")", 1)[-1].strip())
    return "\n".join(parts)


def extract_user_text_from_messages(messages: list[dict]) -> str:
    return "\n".join(
        m.get("text", "") for m in messages if m.get("sender") == "user" and m.get("text")
    )


def detect_topics_regex(text: str, only_topics: Optional[Iterable[str]] = None) -> list[str]:
    if not _compiled_topics:
        load_taxonomy()
    found = []
    lower = text.lower()
    allowed = set(only_topics) if only_topics else None
    for topic, patterns in _compiled_topics.items():
        if allowed is not None and topic not in allowed:
            continue
        if any(p.search(lower) or p.search(text) for p in patterns):
            found.append(topic)
    return found


def detect_topics(text: str, only_topics: Optional[Iterable[str]] = None) -> list[str]:
    """Regex keywords ∪ E5 prototype similarity (multilingual / paraphrase)."""
    regex_hits = set(detect_topics_regex(text, only_topics))
    allowed = set(only_topics) if only_topics else None
    if USE_TOPIC_EMBEDDINGS:
        emb_hits = set(
            detect_topics_embedding(text, only_topics=allowed)
        )
        combined = sorted(regex_hits | emb_hits)
        return combined
    return sorted(regex_hits)


def detect_lenders(text: str) -> list[str]:
    if not _compiled_lenders:
        load_taxonomy()
    found = []
    for lender, patterns in _compiled_lenders.items():
        if any(p.search(text) for p in patterns):
            found.append(lender)
    return found


def detect_sentiment(text: str) -> str:
    if not _compiled_negative:
        load_taxonomy()
    lower = text.lower()
    if any(p.search(lower) or p.search(text) for p in _compiled_negative):
        return "negative"
    if any(p.search(lower) or p.search(text) for p in _compiled_positive):
        return "positive"
    return "neutral"


def detect_language(text: str) -> str:
    if len(text.strip()) < 20:
        return "mixed"
    try:
        import langdetect

        return langdetect.detect(text)
    except Exception:
        return "mixed"


def enrich_chunk(
    chunk_text: str,
    user_text: str | None = None,
    *,
    tag_from_user_only: bool = True,
) -> dict:
    """
    Tag topics/lenders/sentiment from USER intent only by default.

    chunk_text may still include [assistant] lines for RAG context, but
    assistant boilerplate (closure emails, 'CLOSED' status) must not tag chunks.
    """
    user_signal = (user_text or "").strip()
    if not user_signal and tag_from_user_only:
        user_signal = extract_user_text(chunk_text)
    if not user_signal:
        user_signal = chunk_text

    topics = detect_topics(user_signal)
    lenders = detect_lenders(user_signal)
    return {
        "topics": ",".join(topics) if topics else "",
        "lenders": ",".join(lenders) if lenders else "",
        "sentiment_proxy": detect_sentiment(user_signal),
        "language": detect_language(user_signal or chunk_text),
    }


def chunk_user_matches_filter_topics(
    chunk_text: str, filter_topics: Iterable[str], *, regex_only: bool = False
) -> bool:
    """Retrieval guard: filtered topic must appear in user lines, not assistant-only."""
    if not filter_topics:
        return True
    user_text = extract_user_text(chunk_text)
    if not user_text.strip():
        return False
    if regex_only:
        user_topics = set(detect_topics_regex(user_text, only_topics=filter_topics))
    else:
        user_topics = set(detect_topics(user_text, only_topics=filter_topics))
    return bool(user_topics & set(filter_topics))


def chunk_user_matches_filter_lenders(user_text: str, filter_lenders: Iterable[str]) -> bool:
    if not filter_lenders:
        return True
    if not user_text.strip():
        return False
    found = set(detect_lenders(user_text))
    return bool(found & set(filter_lenders))


QUALIFIER_TERMS: dict[str, list[str]] = {
    "new": ["new", "fresh", "first time", "first-time", "naya", "nayi", "नया", "नई"],
    "existing": ["existing", "current", "already have", "renew", "top up existing"],
    "balance_transfer": ["balance transfer", "bt loan", "transfer loan"],
    "top_up": ["top up", "top-up", "topup", "additional loan"],
    "fresh": ["fresh", "new loan", "first loan"],
}


def text_matches_qualifiers(text: str, qualifiers: Iterable[str]) -> bool:
    if not qualifiers:
        return True
    low = text.lower()
    for q in qualifiers:
        terms = QUALIFIER_TERMS.get(q, [q.replace("_", " ")])
        if not any(t.lower() in low for t in terms):
            return False
    return True


def user_turn_cooccur_ok(
    text: str,
    filter_topics: Iterable[str] | None,
    filter_lenders: Iterable[str] | None,
) -> bool:
    """Lender AND topic must appear in the same user turn text."""
    ft = list(filter_topics or [])
    fl = list(filter_lenders or [])
    if not ft or not fl:
        return True
    return chunk_user_matches_filter_topics(f"[user] {text}", ft) and chunk_user_matches_filter_lenders(
        text, fl
    )


def topics_list(topics_str: str) -> list[str]:
    return [t for t in topics_str.split(",") if t]


def lenders_list(lenders_str: str) -> list[str]:
    return [l for l in lenders_str.split(",") if l]


def metadata_match_bonus(
    chunk_topics: str,
    chunk_lenders: str,
    chunk_sentiment: str,
    filter_topics: Optional[Iterable[str]],
    filter_lenders: Optional[Iterable[str]],
    filter_sentiment: Optional[str],
) -> float:
    if not filter_topics and not filter_lenders and not filter_sentiment:
        return 0.5

    score_parts = []
    ct = set(topics_list(chunk_topics))
    cl = set(lenders_list(chunk_lenders))

    if filter_topics:
        ft = set(filter_topics)
        score_parts.append(len(ct & ft) / max(len(ft), 1))
    if filter_lenders:
        fl = set(filter_lenders)
        score_parts.append(len(cl & fl) / max(len(fl), 1))
    if filter_sentiment and filter_sentiment != "any":
        score_parts.append(1.0 if chunk_sentiment == filter_sentiment else 0.0)

    if not score_parts:
        return 0.5
    return sum(score_parts) / len(score_parts)


# Load on import
load_taxonomy()

"""Contamination guards and audit metrics."""
from __future__ import annotations

from src.config import MIN_DENSE_SCORE, MIN_RERANK_SCORE, MIN_RRF_SCORE
from src.metadata import chunk_user_matches_filter_topics


def user_turn_matches_topics(text: str, filter_topics: list[str] | None) -> bool:
    if not filter_topics:
        return True
    wrapped = f"[user] {text}"
    return chunk_user_matches_filter_topics(wrapped, filter_topics)


def audit_turn(
    *,
    text: str,
    dense_score: float,
    rrf_score: float,
    rerank_score: float,
    filter_topics: list[str] | None,
    min_dense: float | None = None,
) -> tuple[bool, list[str]]:
    flags: list[str] = []
    min_dense = min_dense if min_dense is not None else MIN_DENSE_SCORE

    if dense_score < min_dense:
        flags.append("low_dense_confidence")
    if rrf_score < MIN_RRF_SCORE:
        flags.append("low_rrf_confidence")
    if rerank_score < MIN_RERANK_SCORE:
        flags.append("low_rerank_confidence")
    if filter_topics and not user_turn_matches_topics(text, filter_topics):
        flags.append("topic_mismatch_user_line")

    # Assistant pollution should not appear — user_turns are user-only
    if text.strip().startswith("[assistant]"):
        flags.append("assistant_pollution")

    reject = "topic_mismatch_user_line" in flags or "assistant_pollution" in flags
    if not reject and not filter_topics:
        if rerank_score < MIN_RERANK_SCORE and dense_score < 0.42:
            flags.append("below_broad_query_threshold")
            reject = True
    elif not reject and filter_topics and rerank_score < MIN_RERANK_SCORE:
        flags.append("low_rerank_confidence")
        reject = True
    return not reject, flags


_SERIOUS = frozenset({"topic_mismatch_user_line", "assistant_pollution"})


def contamination_rate(hits: list) -> float:
    """Fraction of hits with serious contamination (not soft confidence warnings)."""
    if not hits:
        return 0.0
    flagged = 0
    for h in hits:
        flags = getattr(h, "contamination_flags", None) or []
        if any(f in _SERIOUS for f in flags):
            flagged += 1
    return flagged / len(hits)

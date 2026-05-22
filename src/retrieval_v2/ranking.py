"""User-level aggregation after turn-level fusion."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from src.config import (
    MULTI_HIT_BOOST,
    RECENCY_HALF_LIFE_DAYS,
    RECENCY_WEIGHT,
    RRF_WEIGHT,
    RERANK_WEIGHT,
)


def _parse_ts(ts: str) -> datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts[:19], fmt)
        except ValueError:
            continue
    return None


def recency_factor(ts: str, ref: datetime | None = None) -> float:
    dt = _parse_ts(ts)
    if not dt:
        return 0.5
    ref = ref or datetime.utcnow()
    days = max(0.0, (ref - dt).total_seconds() / 86400.0)
    import math

    return math.exp(-0.693 * days / max(RECENCY_HALF_LIFE_DAYS, 1.0))


def aggregate_user_scores(
    turn_rows: list[dict],
    *,
    ref_time: datetime | None = None,
) -> list[dict]:
    """
    turn_rows: dicts with user_id, message_id, rrf_score, rerank_score, timestamp, ...
    Returns one row per user_id with combined score.
    """
    by_user: dict[str, list[dict]] = defaultdict(list)
    for row in turn_rows:
        by_user[row["user_id"]].append(row)

    aggregated: list[dict] = []
    for user_id, hits in by_user.items():
        hits.sort(key=lambda h: h.get("rerank_score", h.get("rrf_score", 0)), reverse=True)
        best = hits[0]
        hit_count = len(hits)
        rrf_best = max(h.get("rrf_score", 0) for h in hits)
        rerank_best = max(h.get("rerank_score", 0) for h in hits)
        rec = max(recency_factor(h.get("timestamp", ""), ref_time) for h in hits)

        # score = w_r * rerank + w_f * rrf + multi_hit + recency
        multi = MULTI_HIT_BOOST * (hit_count - 1) if hit_count > 1 else 0.0
        final = (
            RERANK_WEIGHT * rerank_best
            + RRF_WEIGHT * rrf_best
            + multi
            + RECENCY_WEIGHT * rec
        )

        aggregated.append(
            {
                **best,
                "hit_count": hit_count,
                "score": final,
                "rrf_score": rrf_best,
                "rerank_score": rerank_best,
            }
        )

    aggregated.sort(key=lambda x: x["score"], reverse=True)
    return aggregated

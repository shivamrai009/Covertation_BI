"""Cross-encoder reranking (mandatory in V2 when model loads)."""
from __future__ import annotations

import os
from functools import lru_cache

from src.config import RERANK_TOP_N, RERANKER_MODEL

_cross_encoder = None
_load_failed = False


def _try_load():
    global _cross_encoder, _load_failed
    if _load_failed:
        return False
    if _cross_encoder is not None:
        return True
    if os.environ.get("USE_RERANKER", "1").lower() in ("0", "false", "no"):
        _load_failed = True
        return False
    try:
        from sentence_transformers import CrossEncoder

        try:
            _cross_encoder = CrossEncoder(RERANKER_MODEL, max_length=512)
        except Exception:
            _cross_encoder = CrossEncoder(RERANKER_MODEL)
        return True
    except Exception:
        _load_failed = True
        return False


@lru_cache(maxsize=1)
def reranker_backend() -> str:
    if _try_load():
        return f"cross-encoder/{RERANKER_MODEL}"
    return "disabled"


def rerank_pairs(
    query: str,
    passages: list[tuple[str, str]],
    *,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """
    passages: [(id, text), ...]
    Returns [(id, normalized_score)] sorted desc.
    """
    top_n = top_n or RERANK_TOP_N
    if not passages:
        return []

    if not _try_load():
        return [(pid, 1.0 / (i + 1)) for i, (pid, _) in enumerate(passages[:top_n])]

    pairs = [[query, text] for _, text in passages]
    raw = _cross_encoder.predict(pairs)
    scored = list(zip([p[0] for p in passages], [float(s) for s in raw]))
    scored.sort(key=lambda x: x[1], reverse=True)

    # Min-max normalize to [0,1] for fusion with user-level scores
    if len(scored) > 1:
        vals = [s for _, s in scored]
        lo, hi = min(vals), max(vals)
        span = hi - lo + 1e-9
        scored = [(pid, (s - lo) / span) for pid, s in scored]

    return scored[:top_n]

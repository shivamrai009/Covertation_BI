"""Multilingual topic labels via E5 prototype similarity (any language / paraphrase)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from src.config import (
    PROJECT_ROOT,
    TOPIC_EMBEDDING_MARGIN,
    TOPIC_EMBEDDING_MAX_PER_CHUNK,
    TOPIC_EMBEDDING_THRESHOLD,
    TOPICS_CONFIG,
    USE_TOPIC_EMBEDDINGS,
)
from src.embeddings import cosine_similarity, embed_passages, embedding_backend

_CACHE_DIR = PROJECT_ROOT / ".cache"
_PROTOTYPE_CACHE = _CACHE_DIR / "topic_prototype_vectors.npz"

_topic_prototypes: dict[str, str] = {}
_topic_vectors: dict[str, np.ndarray] | None = None


def _default_prototypes() -> dict[str, str]:
    """Fallback multilingual descriptions if YAML omits topic_prototypes."""
    return {
        "home_loan": (
            "home loan housing mortgage property loan ghar loan vasati "
            "interest rate reduction housing finance"
        ),
        "emi_payment": (
            "EMI equated monthly installment payment deduct double deduction "
            "kisht challan monthly payment failure"
        ),
        "settlement": (
            "loan settlement settle settled negotiated reduced payoff "
            "samjhauta one time settlement offer"
        ),
        "legal_escalation": (
            "legal court lawyer police consumer forum legal notice "
            "harassment threat sue litigation"
        ),
        "account_closure": (
            "close account account closure NOC zero balance loan closed "
            "khata band inactive account removal credit report"
        ),
        "credit_score": (
            "credit score cibil experian credit report score improve increase "
            "why score dropped credit rating"
        ),
        "harassment": (
            "harassment threaten agent calling abuse dhamki pareshan "
            "recovery agent misconduct"
        ),
        "subscription": (
            "subscription subscribe cancel membership plan billing recurring"
        ),
        "reopen_issue": (
            "reopen ticket again same issue follow up dubara phir se "
            "ticket id unresolved"
        ),
    }


def load_topic_prototypes(path: Path | None = None) -> dict[str, str]:
    global _topic_prototypes
    path = path or TOPICS_CONFIG
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("topic_prototypes") or {}
    defaults = _default_prototypes()
    merged = dict(defaults)
    merged.update({k: str(v) for k, v in raw.items()})
    # Only topics defined in taxonomy
    topic_ids = set((data.get("topics") or {}).keys())
    _topic_prototypes = {k: v for k, v in merged.items() if k in topic_ids}
    return _topic_prototypes


def _ensure_topic_vectors() -> dict[str, np.ndarray]:
    global _topic_vectors
    if _topic_vectors is not None:
        return _topic_vectors

    if not _topic_prototypes:
        load_topic_prototypes()

    if "hashing-fallback" in embedding_backend():
        _topic_vectors = {}
        return _topic_vectors

    ids = list(_topic_prototypes.keys())
    texts = [_topic_prototypes[i] for i in ids]

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if _PROTOTYPE_CACHE.exists():
        try:
            cached = np.load(_PROTOTYPE_CACHE, allow_pickle=True)
            if list(cached["ids"]) == ids:
                _topic_vectors = {
                    ids[i]: cached["vectors"][i] for i in range(len(ids))
                }
                return _topic_vectors
        except Exception:
            pass

    matrix = embed_passages(texts)
    _topic_vectors = {ids[i]: matrix[i] for i in range(len(ids))}
    np.savez(
        _PROTOTYPE_CACHE,
        ids=np.array(ids, dtype=object),
        vectors=np.stack([_topic_vectors[i] for i in ids]),
    )
    return _topic_vectors


def classify_topics_embedding(
    text: str,
    only_topics: Optional[set[str]] = None,
    threshold: float | None = None,
) -> list[tuple[str, float]]:
    """Return (topic_id, similarity) for topics above threshold."""
    if not USE_TOPIC_EMBEDDINGS or not text.strip():
        return []

    vectors = _ensure_topic_vectors()
    if not vectors:
        return []

    threshold = threshold if threshold is not None else TOPIC_EMBEDDING_THRESHOLD
    snippet = text.strip()[:2000]
    vec = embed_passages([snippet])[0]

    scored = []
    for topic_id, proto_vec in vectors.items():
        if only_topics is not None and topic_id not in only_topics:
            continue
        scored.append((topic_id, cosine_similarity(vec, proto_vec)))
    scored.sort(key=lambda x: x[1], reverse=True)
    if not scored or scored[0][1] < threshold:
        return []
    top_sim = scored[0][1]
    hits = [
        (topic_id, sim)
        for topic_id, sim in scored[: TOPIC_EMBEDDING_MAX_PER_CHUNK + 1]
        if sim >= threshold and sim >= top_sim - TOPIC_EMBEDDING_MARGIN
    ][:TOPIC_EMBEDDING_MAX_PER_CHUNK]
    return hits


def detect_topics_embedding(
    text: str,
    only_topics: Optional[set[str]] = None,
) -> list[str]:
    return [t for t, _ in classify_topics_embedding(text, only_topics)]


def detect_topics_embedding_batch(
    texts: list[str],
    threshold: float | None = None,
) -> list[list[str]]:
    """Batch classify user texts (fast path for metadata backfill)."""
    if not USE_TOPIC_EMBEDDINGS or not texts:
        return [[] for _ in texts]

    vectors = _ensure_topic_vectors()
    if not vectors:
        return [[] for _ in texts]

    threshold = threshold if threshold is not None else TOPIC_EMBEDDING_THRESHOLD
    ids = list(vectors.keys())
    proto = np.stack([vectors[i] for i in ids])
    snippets = [t.strip()[:2000] if t.strip() else " " for t in texts]
    matrix = embed_passages(snippets, batch_size=64)

    results: list[list[str]] = []
    max_n = TOPIC_EMBEDDING_MAX_PER_CHUNK
    margin = TOPIC_EMBEDDING_MARGIN

    for row in matrix:
        scored = [
            (ids[j], cosine_similarity(row, proto[j])) for j in range(len(ids))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored or scored[0][1] < threshold:
            results.append([])
            continue
        top_sim = scored[0][1]
        hits = [
            topic_id
            for topic_id, sim in scored[: max_n + 1]
            if sim >= threshold and sim >= top_sim - margin
        ][:max_n]
        results.append(hits)
    return results

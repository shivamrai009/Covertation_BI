"""Dense ANN retrieval on user_turns Chroma collection."""
from __future__ import annotations

import logging
import numpy as np
import chromadb

from src.config import CHROMA_PATH, DENSE_TOP_K, MAX_CANDIDATE_RANK, chroma_user_turn_collection_name
from src.retrieval_v2.embeddings import embed_query

# Back-compat alias (e5 collection name); prefer chroma_user_turn_collection_name().
USER_TURN_COLLECTION = "user_turns_v1"
logger = logging.getLogger(__name__)


def get_user_turn_collection(name: str | None = None):
    coll_name = name or chroma_user_turn_collection_name()
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine"},
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def dense_search_within(
    query_vec: np.ndarray,
    candidate_ids: set[str],
    *,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Score all candidates by cosine (exact re-rank when |candidates| is moderate)."""
    top_k = top_k or DENSE_TOP_K
    collection = get_user_turn_collection()
    ids_list = list(candidate_ids)
    if not ids_list:
        return []

    ranked: list[tuple[str, float]] = []
    batch = 200
    for i in range(0, len(ids_list), batch):
        batch_ids = ids_list[i : i + batch]
        got = collection.get(ids=batch_ids, include=["embeddings"])
        embs = got.get("embeddings")
        for idx, mid in enumerate(got["ids"] or []):
            if embs is None or idx >= len(embs):
                continue
            emb = embs[idx]
            if emb is None:
                continue
            vec = np.array(emb, dtype=np.float32)
            ranked.append((mid, _cosine(query_vec, vec)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def dense_search_global(
    query: str,
    *,
    candidate_ids: set[str] | None = None,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    top_k = top_k or DENSE_TOP_K
    collection = get_user_turn_collection()
    try:
        qvec = np.array(embed_query(query), dtype=np.float32)
    except Exception as exc:
        logger.warning("Dense embed failed; skipping dense search: %s", exc)
        return []
    n = min(top_k * 3, 200) if candidate_ids is None else min(len(candidate_ids), MAX_CANDIDATE_RANK)

    if candidate_ids is not None and len(candidate_ids) <= MAX_CANDIDATE_RANK:
        return dense_search_within(qvec, candidate_ids, top_k=top_k)

    try:
        results = collection.query(
            query_embeddings=[qvec.tolist()],
            n_results=n,
            include=["distances"],
        )
    except Exception as exc:
        logger.warning("Dense Chroma query failed; skipping dense search: %s", exc)
        return []
    if not results["ids"] or not results["ids"][0]:
        return []

    out: list[tuple[str, float]] = []
    for idx, mid in enumerate(results["ids"][0]):
        if candidate_ids is not None and mid not in candidate_ids:
            continue
        dense_score = 1.0 - results["distances"][0][idx]
        out.append((mid, dense_score))
    out.sort(key=lambda x: x[1], reverse=True)
    return out[:top_k]

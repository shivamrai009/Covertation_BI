"""Embeddings: local E5 (default) or Gemini API."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from src.config import EMBEDDING_BACKEND, EMBEDDING_MODEL

_USE_ST: bool | None = None
_hasher = None


def _use_gemini() -> bool:
    return EMBEDDING_BACKEND in ("gemini", "google")


def _embed_dim() -> int:
    if _use_gemini():
        from src.gemini_embeddings import embed_dim

        return embed_dim()
    return 384


def _try_load_sentence_transformer() -> bool:
    global _USE_ST
    if _use_gemini():
        return False
    if _USE_ST is not None:
        return _USE_ST
    if os.environ.get("USE_SENTENCE_TRANSFORMERS", "1").lower() in ("0", "false", "no"):
        _USE_ST = False
        return False
    try:
        from sentence_transformers import SentenceTransformer

        try:
            SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        except Exception:
            SentenceTransformer(EMBEDDING_MODEL)
        _USE_ST = True
    except Exception:
        _USE_ST = False
    return _USE_ST


@lru_cache(maxsize=1)
def get_st_model():
    from sentence_transformers import SentenceTransformer

    local_only = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true")
    return SentenceTransformer(EMBEDDING_MODEL, local_files_only=local_only)


def _get_hasher():
    global _hasher
    if _hasher is None:
        from sklearn.feature_extraction.text import HashingVectorizer

        _hasher = HashingVectorizer(n_features=2048, alternate_sign=False, ngram_range=(1, 2))
    return _hasher


def _fallback_embed(texts: list[str]) -> np.ndarray:
    dim = _embed_dim()
    hasher = _get_hasher()
    matrix = hasher.transform(texts).toarray().astype(np.float32)
    if matrix.shape[1] < dim:
        matrix = np.hstack([matrix, np.zeros((matrix.shape[0], dim - matrix.shape[1]), dtype=np.float32)])
    elif matrix.shape[1] > dim:
        matrix = matrix[:, :dim]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return matrix / norms


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if _use_gemini():
        from src.gemini_embeddings import embed_passages as gem

        return gem(texts)
    prefixed = [f"passage: {t}" if not t.startswith("passage:") else t for t in texts]
    if _try_load_sentence_transformer():
        return np.array(get_st_model().encode(prefixed, batch_size=batch_size, show_progress_bar=len(texts) > 50))
    return _fallback_embed(prefixed)


def embed_query(text: str) -> np.ndarray:
    if _use_gemini():
        from src.gemini_embeddings import embed_query as gem

        return gem(text)
    prefixed = f"query: {text}" if not text.startswith("query:") else text
    if _try_load_sentence_transformer():
        return np.array(get_st_model().encode([prefixed])[0])
    return _fallback_embed([prefixed])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = a / (np.linalg.norm(a) + 1e-9)
    b_norm = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a_norm, b_norm))


def embedding_backend() -> str:
    if _use_gemini():
        from src.config import GEMINI_EMBEDDING_MODEL

        return f"gemini/{GEMINI_EMBEDDING_MODEL}"
    if _try_load_sentence_transformer():
        return f"sentence-transformers/{EMBEDDING_MODEL}"
    return "hashing-fallback"

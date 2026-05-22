"""Dense embeddings for user-turn retrieval (separate model from chunk index)."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from src.config import EMBEDDING_BACKEND, RETRIEVAL_EMBEDDING_MODEL

_USE_ST: bool | None = None


def _use_gemini() -> bool:
    return EMBEDDING_BACKEND in ("gemini", "google")


def _model_prefix() -> tuple[str, str]:
    """(passage_prefix, query_prefix) per model family."""
    m = RETRIEVAL_EMBEDDING_MODEL.lower()
    if "e5" in m or "bge-m3" in m:
        return "passage: ", "query: "
    return "", ""


def _try_load() -> bool:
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
            SentenceTransformer(RETRIEVAL_EMBEDDING_MODEL, local_files_only=True)
        except Exception:
            SentenceTransformer(RETRIEVAL_EMBEDDING_MODEL)
        _USE_ST = True
    except Exception:
        _USE_ST = False
    return _USE_ST


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    local = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true")
    return SentenceTransformer(RETRIEVAL_EMBEDDING_MODEL, local_files_only=local)


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if _use_gemini():
        from src.gemini_embeddings import embed_passages as gem

        return gem(texts)
    pp, _ = _model_prefix()
    prefixed = [f"{pp}{t}" if pp and not t.startswith(pp.strip()) else t for t in texts]
    if _try_load():
        return np.array(
            get_model().encode(prefixed, batch_size=batch_size, show_progress_bar=len(texts) > 100)
        )
    from src.embeddings import embed_passages as legacy

    return legacy(texts, batch_size=batch_size)


def embed_query(text: str) -> np.ndarray:
    if _use_gemini():
        from src.gemini_embeddings import embed_query as gem

        return gem(text)
    _, qp = _model_prefix()
    prefixed = f"{qp}{text}" if qp and not text.startswith(qp.strip()) else text
    if _try_load():
        return np.array(get_model().encode([prefixed])[0])
    from src.embeddings import embed_query as legacy

    return legacy(text)


def embedding_backend() -> str:
    if _use_gemini():
        from src.config import GEMINI_EMBEDDING_MODEL

        return f"gemini/{GEMINI_EMBEDDING_MODEL}"
    if _try_load():
        return f"sentence-transformers/{RETRIEVAL_EMBEDDING_MODEL}"
    return "hashing-fallback"

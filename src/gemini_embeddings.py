"""Gemini API embeddings for Chroma (google-genai, 768-d with matryoshka)."""
from __future__ import annotations

import logging
import os
import time
from typing import List

import numpy as np

from src.config import GEMINI_EMBEDDING_MODEL, GEMINI_VECTOR_DIM, gemini_api_key

logger = logging.getLogger(__name__)

_RETRYABLE = ("429", "503", "resource exhausted", "rate", "quota", "too many requests")


def embed_dim() -> int:
    return GEMINI_VECTOR_DIM


def _client():
    from google import genai

    key = gemini_api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY required for Gemini embeddings")
    return genai.Client(api_key=key)


def _embed_config(task_type: str) -> dict:
    cfg: dict = {"task_type": task_type.replace("retrieval_", "RETRIEVAL_").upper()}
    if "gemini-embedding" in GEMINI_EMBEDDING_MODEL:
        cfg["output_dimensionality"] = GEMINI_VECTOR_DIM
    return cfg


def _is_retryable(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in _RETRYABLE)


def _embed_batch_genai(client, texts: list[str], task_type: str) -> list[list[float]]:
    result = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=texts,
        config=_embed_config(task_type),
    )
    vectors = [list(e.values) for e in result.embeddings]
    for vec in vectors:
        if len(vec) != GEMINI_VECTOR_DIM:
            raise RuntimeError(
                f"Expected {GEMINI_VECTOR_DIM}-d from {GEMINI_EMBEDDING_MODEL}, got {len(vec)}"
            )
    return vectors


def _embed_batch_with_retries(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []
    client = _client()
    max_retries = int(os.environ.get("GEMINI_EMBED_MAX_RETRIES", "6"))
    base_delay = float(os.environ.get("GEMINI_EMBED_RETRY_BASE_SEC", "2.0"))

    last_exc: BaseException | None = None
    for attempt in range(max_retries):
        try:
            return _embed_batch_genai(client, texts, task_type)
        except Exception as exc:
            last_exc = exc
            if not _is_retryable(exc) or attempt >= max_retries - 1:
                raise
            wait = base_delay * (2**attempt)
            logger.warning(
                "Gemini embed rate limit (attempt %d/%d), sleeping %.1fs: %s",
                attempt + 1,
                max_retries,
                wait,
                exc,
            )
            time.sleep(wait)
    raise RuntimeError("Gemini embed failed") from last_exc


def embed_passages(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, GEMINI_VECTOR_DIM), dtype=np.float32)

    batch_size = int(os.environ.get("GEMINI_EMBED_BATCH", "8"))
    delay = float(os.environ.get("GEMINI_EMBED_DELAY_SEC", "0.15"))
    out: list[list[float]] = []
    total = len(texts)

    for i in range(0, total, batch_size):
        chunk = texts[i : i + batch_size]
        out.extend(_embed_batch_with_retries(chunk, task_type="RETRIEVAL_DOCUMENT"))
        if delay and i + batch_size < total:
            time.sleep(delay)
        if (i // batch_size) % 25 == 0 and i > 0:
            logger.info("Gemini embed progress: %d/%d passages", min(i + batch_size, total), total)

    return np.array(out, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    q = text.strip()
    if q.startswith("query:"):
        q = q[6:].strip()
    return _embed_batch_with_retries([q], task_type="RETRIEVAL_QUERY")[0]

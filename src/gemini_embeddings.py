"""Gemini API embeddings (replaces local E5 when EMBEDDING_BACKEND=gemini)."""
from __future__ import annotations

import os
import time
from typing import List

import numpy as np

from src.config import GEMINI_EMBEDDING_MODEL, gemini_api_key

_DIM = 768


def _client():
    import google.generativeai as genai

    key = gemini_api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY required for Gemini embeddings")
    genai.configure(api_key=key)
    return genai


def embed_dim() -> int:
    return _DIM


def _embed_batch(texts: List[str], task_type: str) -> np.ndarray:
    genai = _client()
    model = GEMINI_EMBEDDING_MODEL
    if not model.startswith("models/"):
        model = f"models/{model}"

    out: list[list[float]] = []
    batch = int(os.environ.get("GEMINI_EMBED_BATCH", "16"))
    delay = float(os.environ.get("GEMINI_EMBED_DELAY_SEC", "0.05"))

    for i in range(0, len(texts), batch):
        chunk = texts[i : i + batch]
        try:
            res = genai.embed_content(model=model, content=chunk, task_type=task_type)
            embs = res.get("embedding") if isinstance(res, dict) else None
            if embs and isinstance(embs[0], (int, float)):
                out.append(embs)
            elif embs:
                out.extend(embs)
            else:
                for t in chunk:
                    r = genai.embed_content(model=model, content=t, task_type=task_type)
                    out.append(r["embedding"])
        except TypeError:
            for t in chunk:
                r = genai.embed_content(model=model, content=t, task_type=task_type)
                out.append(r["embedding"])
        except Exception:
            for t in chunk:
                r = genai.embed_content(model=model, content=t, task_type=task_type)
                out.append(r["embedding"])
        if delay:
            time.sleep(delay)

    return np.array(out, dtype=np.float32)


def embed_passages(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, _DIM), dtype=np.float32)
    return _embed_batch(texts, task_type="retrieval_document")


def embed_query(text: str) -> np.ndarray:
    return _embed_batch([text], task_type="retrieval_query")[0]

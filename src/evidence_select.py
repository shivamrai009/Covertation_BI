"""Compress evidence: user snippets, dedupe, MMR-lite (no LLM)."""
from __future__ import annotations

import re
from typing import Iterable

from src.metadata import extract_user_text


def user_sentences(chunk_text: str, max_per_chunk: int = 8) -> list[str]:
    text = extract_user_text(chunk_text) or chunk_text
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip()
        if len(p) < 12:
            continue
        if p not in out:
            out.append(p[:280])
        if len(out) >= max_per_chunk:
            break
    return out


def _overlap_score(query: str, sentence: str) -> float:
    q = set(re.findall(r"\w+", query.lower(), flags=re.UNICODE))
    s = set(re.findall(r"\w+", sentence.lower(), flags=re.UNICODE))
    if not q or not s:
        return 0.0
    return len(q & s) / (len(q) ** 0.5 * len(s) ** 0.5 + 1e-9)


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_snippets(
    query: str,
    sentences: Iterable[str],
    *,
    k: int = 3,
    lambda_mmr: float = 0.7,
) -> list[str]:
    pool = list(dict.fromkeys(s for s in sentences if s.strip()))
    if not pool:
        return []
    rel = [(s, _overlap_score(query, s)) for s in pool]
    rel.sort(key=lambda x: x[1], reverse=True)
    selected: list[str] = []
    selected_sets: list[set] = []
    while rel and len(selected) < k:
        best_idx, best_val = 0, -1e9
        for i, (sent, rscore) in enumerate(rel):
            tok = set(re.findall(r"\w+", sent.lower(), flags=re.UNICODE))
            div = 0.0
            if selected_sets:
                div = max(_jaccard(tok, st) for st in selected_sets)
            val = lambda_mmr * rscore - (1 - lambda_mmr) * div
            if val > best_val:
                best_val, best_idx = val, i
        sent, _ = rel.pop(best_idx)
        selected.append(sent)
        selected_sets.append(set(re.findall(r"\w+", sent.lower(), flags=re.UNICODE)))
    return selected

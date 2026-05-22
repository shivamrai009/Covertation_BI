"""Blind anonymization for human labeling."""
from __future__ import annotations

import hashlib
import random
from typing import Any

from src.metadata import extract_user_text


def anonymize_evidence(chunk_text: str, *, max_chars: int = 900) -> str:
    """Evidence-only: user lines, no scores/metadata/system hints."""
    text = extract_user_text(chunk_text) or chunk_text
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("[assistant]"):
            continue
        if line.startswith("[user]"):
            line = line.split(")", 1)[-1].strip() if ")" in line else line.replace("[user]", "").strip()
        lines.append(line)
    body = "\n".join(l for l in lines if l).strip()
    if len(body) > max_chars:
        body = body[: max_chars - 3] + "..."
    return body or "(empty user evidence)"


def make_slot_id(query_id: str, user_id: str, salt: str = "blind_v1") -> str:
    h = hashlib.sha256(f"{salt}:{query_id}:{user_id}".encode()).hexdigest()[:10]
    return f"s_{h}"


def build_blind_pool(
    query_id: str,
    query_text: str,
    candidates: list[dict],
    *,
    seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    candidates: [{user_id, evidence_text, systems: [v1|v2], v1_rank, v2_rank, ...}]
    Returns (blind_doc for annotators, manifest for admins).
    """
    rng = random.Random(seed if seed is not None else hash(query_id) % (2**32))
    slots = []
    manifest_slots = {}

    shuffled = list(candidates)
    rng.shuffle(shuffled)

    for i, cand in enumerate(shuffled):
        slot_id = make_slot_id(query_id, cand["user_id"])
        evidence = anonymize_evidence(cand.get("evidence_text", ""))
        slots.append(
            {
                "slot_id": slot_id,
                "position": i + 1,
                "evidence": evidence,
            }
        )
        manifest_slots[slot_id] = {
            "user_id": cand["user_id"],
            "systems": cand.get("systems", []),
            "v1_rank": cand.get("v1_rank"),
            "v2_rank": cand.get("v2_rank"),
            "in_v1": "v1" in cand.get("systems", []),
            "in_v2": "v2" in cand.get("systems", []),
        }

    blind_doc = {
        "query_id": query_id,
        "query": query_text,
        "instructions": (
            "Rate how relevant this customer evidence is to the query. "
            "Do not infer system or rank. Grades: 0=irrelevant, 1=weak, 2=relevant, 3=highly relevant."
        ),
        "candidates": slots,
        "n_candidates": len(slots),
    }
    manifest = {
        "query_id": query_id,
        "query": query_text,
        "seed": seed,
        "slots": manifest_slots,
    }
    return blind_doc, manifest

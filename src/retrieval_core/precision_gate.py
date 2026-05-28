"""Final precision filters — rerank-first; lexical checks only when cohort is not pre-filtered."""
from __future__ import annotations

import re
from typing import Any

from src.config import (
    MIN_SEMANTIC_RERANK_SCORE,
    MIN_SEMANTIC_RERANK_SCORE_LENDER,
    SEMANTIC_PRODUCT_RERANK_FALLBACK,
    SEMANTIC_RELATIVE_SCORE_GAP,
)
from src.intent.taxonomy import load_intent_taxonomy, valid_topic_keys
from src.metadata import chunk_user_matches_filter_lenders
from src.retrieval_core.synonym_expansion import phrases_for_product
from src.retrieval_v2.contamination import user_turn_matches_topics

_STRICT_PRODUCT_GATE = frozenset(
    {
        "HOME_LOAN",
        "EMAIL_DRAFTING",
        "EMI_SUPPORT",
        "CREDIT_SCORE",
        "DISPUTE",
        "SETTLEMENT",
        "ACCOUNT_CLOSURE",
        "CREDIT_CARD",
        "HEALTH_INSURANCE",
    }
)

_QUERY_STOP = frozenset(
    {
        "how",
        "many",
        "users",
        "user",
        "who",
        "are",
        "about",
        "the",
        "and",
        "for",
        "with",
        "find",
        "show",
        "those",
        "talking",
        "asking",
        "querying",
        "discussing",
        "mentioning",
    }
)


def _turn_mentions_query_terms(text: str, query: str) -> bool:
    tokens = [
        t
        for t in re.findall(r"[a-zA-Z]{3,}", query.lower())
        if t not in _QUERY_STOP
    ]
    if not tokens:
        return True
    lower = text.lower()
    return any(re.search(r"\b" + re.escape(t) + r"\b", lower) for t in tokens)


def _turn_matches_product_patterns(text: str, product_id: str) -> bool:
    products = load_intent_taxonomy().get("products") or {}
    cfg = products.get(product_id) or {}
    patterns = list(cfg.get("patterns") or []) + phrases_for_product(product_id)
    lower = text.lower()
    seen: set[str] = set()
    for pat in patterns:
        p = str(pat).lower().strip()
        if len(p) < 3 or p in seen:
            continue
        seen.add(p)
        if re.search(r"\b" + re.escape(p) + r"\b", lower) or p in lower:
            return True
    return False


def _effective_embed_floor(decomposition: dict, profile: str) -> float:
    """Use staged search threshold when set — aligns gate with what retrieval already passed."""
    from src.retrieval_core.query_profile import similarity_floor_for_profile

    staged = decomposition.get("search_threshold") or decomposition.get(
        "broad_search_threshold"
    )
    profile_floor = similarity_floor_for_profile(profile)
    if staged is not None:
        return min(profile_floor, float(staged))
    return profile_floor


def apply_precision_gates(
    users: list[dict],
    *,
    query: str,
    metadata_filters: dict[str, Any] | None = None,
    decomposition: dict | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """
    Drop clear false positives. Trust SQL lender cohort + cross-encoder when set.
    """
    metadata_filters = metadata_filters or {}
    decomposition = decomposition or {}
    intent = decomposition.get("intent") or {}
    # Topic SQL tags only when explicitly filtered — not auto intent topics (too strict).
    topics = valid_topic_keys(list(metadata_filters.get("topics") or []))
    lenders = list(metadata_filters.get("lenders") or [])
    product = intent.get("product")
    profile = str(decomposition.get("retrieval_profile") or "broad_semantic")
    cohort_lender = bool(decomposition.get("lender_cohort_prefiltered"))
    embed_floor = _effective_embed_floor(decomposition, profile)

    min_rerank = MIN_SEMANTIC_RERANK_SCORE
    if profile == "broad_semantic":
        min_rerank = min(min_rerank, 0.32)
    elif profile in ("lender_specific", "lender_product"):
        min_rerank = min(min_rerank, MIN_SEMANTIC_RERANK_SCORE_LENDER)

    meta: dict[str, Any] = {
        "embed_floor": embed_floor,
        "min_rerank": min_rerank,
        "retrieval_profile": profile,
        "lender_cohort_prefiltered": cohort_lender,
        "rejected": 0,
        "rejections_by_user": {},
    }
    if not users:
        return [], meta

    passed: list[dict] = []
    for u in users:
        text = (u.get("best_turn_text") or "").strip()
        if not text:
            meta["rejected"] = int(meta["rejected"]) + 1
            uid = str(u.get("user_id") or "")
            if uid:
                meta["rejections_by_user"][uid] = "empty_text"
            continue

        matched = u.get("sub_queries_matched") or []
        best_hit = max((float(m.get("score") or 0) for m in matched), default=0.0)
        rs = u.get("rerank_score")
        rerank_val = float(rs) if rs is not None else None

        if rerank_val is not None and rerank_val < min_rerank:
            meta["rejected"] = int(meta["rejected"]) + 1
            uid = str(u.get("user_id") or "")
            if uid:
                meta["rejections_by_user"][uid] = "rerank_below_min"
            continue

        strong_rerank = rerank_val is not None and rerank_val >= 0.48
        if not strong_rerank and best_hit < embed_floor:
            meta["rejected"] = int(meta["rejected"]) + 1
            uid = str(u.get("user_id") or "")
            if uid:
                meta["rejections_by_user"][uid] = "embed_floor"
            continue

        if topics and not user_turn_matches_topics(text, topics):
            meta["rejected"] = int(meta["rejected"]) + 1
            uid = str(u.get("user_id") or "")
            if uid:
                meta["rejections_by_user"][uid] = "topic_mismatch"
            continue

        # Lender already enforced via SQL cohort — do not re-require "HDFC" in snippet
        if lenders and not cohort_lender:
            if not chunk_user_matches_filter_lenders(text, lenders):
                meta["rejected"] = int(meta["rejected"]) + 1
                uid = str(u.get("user_id") or "")
                if uid:
                    meta["rejections_by_user"][uid] = "lender_mismatch"
                continue

        if product and product in _STRICT_PRODUCT_GATE:
            has_product = _turn_matches_product_patterns(text, product)
            rerank_ok = rerank_val is not None and rerank_val >= SEMANTIC_PRODUCT_RERANK_FALLBACK
            require_product = bool(
                decomposition.get("require_product_evidence")
                or (lenders and product)
            )
            if require_product:
                if not has_product and not rerank_ok:
                    meta["rejected"] = int(meta["rejected"]) + 1
                    uid = str(u.get("user_id") or "")
                    if uid:
                        meta["rejections_by_user"][uid] = "product_gate"
                    continue
            elif not has_product and not rerank_ok:
                meta["rejected"] = int(meta["rejected"]) + 1
                uid = str(u.get("user_id") or "")
                if uid:
                    meta["rejections_by_user"][uid] = "product_gate"
                continue
        elif not topics and not lenders and not product:
            if profile != "broad_semantic" and not _turn_mentions_query_terms(text, query):
                meta["rejected"] = int(meta["rejected"]) + 1
                uid = str(u.get("user_id") or "")
                if uid:
                    meta["rejections_by_user"][uid] = "query_term_mismatch"
                continue

        u["retrieval_stage"] = u.get("retrieval_stage") or "precision_pass"
        passed.append(u)

    # Relative cut only for large broad result sets (keeps lender queries from going empty)
    if len(passed) > 20 and profile == "broad_semantic":
        scores = [
            float(
                u.get("rerank_score")
                if u.get("rerank_score") is not None
                else u.get("final_score") or 0
            )
            for u in passed
        ]
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        p75_idx = min(n - 1, int(0.75 * (n - 1)))
        rel_floor = max(
            min_rerank,
            sorted_scores[p75_idx],
            max(scores) - SEMANTIC_RELATIVE_SCORE_GAP,
        )
        before = len(passed)
        passed = [
            u
            for u in passed
            if float(
                u.get("rerank_score")
                if u.get("rerank_score") is not None
                else u.get("final_score") or 0
            )
            >= rel_floor
        ]
        meta["relative_floor"] = round(rel_floor, 4)
        meta["rejected"] = int(meta["rejected"]) + (before - len(passed))
        passed_ids = {str(u.get("user_id") or "") for u in passed}
        for u in users:
            uid = str(u.get("user_id") or "")
            if uid and uid not in passed_ids and uid not in meta["rejections_by_user"]:
                meta["rejections_by_user"][uid] = "relative_floor"

    meta["passed"] = len(passed)
    return passed, meta

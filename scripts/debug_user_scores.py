#!/usr/bin/env python3
"""Trace specific user_ids through semantic pipeline stages for a query."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TARGET_IDS = {
    "9162d765-a1be-43fc-a5a1-ab049516c207",
    "94c763c9-2e63-45b2-8430-321122567d05",
    "acbe7f90-ae22-4a9d-8b74-f02343ba9571",
}

QUERY = "Find users who are talking about HDFC home loans"


def main() -> None:
    from src.semantic_pipeline import (
        fuse_results,
        run_semantic_pipeline,
        decompose_query,
        get_gemini_client,
    )
    from src.semantic_pipeline import extract_metadata_filters
    from src.intent.classify_intent import classify_intent
    from src.retrieval_core.rerank_stage import rerank_and_filter_users
    from src.retrieval_core.query_profile import (
        detect_retrieval_profile,
        fusion_score_floor_for_profile,
        similarity_floor_for_profile,
        staged_search_delta,
    )
    from src.config import USE_SEMANTIC_STAGED_RETRIEVAL
    from src.retrieval_core.synonym_expansion import augment_sub_queries
    from src.query_understanding.rewrite import rewrite_query
    from src.retrieval_core.cohort import (
        allowed_user_ids_for_topics,
        intersect_user_sets,
        message_ids_for_users,
    )
    from src.semantic_pipeline import (
        _lender_list_from_filters,
        allowed_user_ids_for_lenders,
        default_embedding_fn,
        get_semantic_chroma_collection,
    )
    from src.retrieval_core.hybrid_search import hybrid_search_sub_query as hybrid

    print("Query:", QUERY)
    print("Targets:", TARGET_IDS)
    print()

    client = get_gemini_client()
    rewrite = rewrite_query(QUERY)
    decomp = decompose_query(rewrite.get("enriched_query") or QUERY, client)
    intent = classify_intent(QUERY, decomp)
    decomp["intent"] = {
        "product": intent.product,
        "topics": intent.topics,
        "confidence": intent.confidence,
        "source": intent.source,
    }
    meta = extract_metadata_filters(QUERY, decomp)
    decomp["metadata_filters"] = meta
    profile = detect_retrieval_profile(QUERY, decomposition=decomp, metadata_filters=meta)
    decomp["retrieval_profile"] = profile
    decomp = augment_sub_queries(decomp, QUERY)

    lenders = _lender_list_from_filters(meta)
    lender_uids = allowed_user_ids_for_lenders(meta)
    topic_uids = allowed_user_ids_for_topics(meta.get("topics"))
    allowed = intersect_user_sets(lender_uids, topic_uids)
    decomp["lender_cohort_prefiltered"] = bool(lenders and lender_uids is not None)
    msg_ids = message_ids_for_users(allowed)

    print(f"Profile: {profile}")
    print(f"Lenders: {lenders}")
    print(f"Lender cohort size: {len(lender_uids) if lender_uids else 'none'}")
    print(f"Targets in lender cohort: {TARGET_IDS <= (allowed or set())}")
    for tid in TARGET_IDS:
        in_cohort = allowed is None or tid in allowed
        print(f"  {tid[:8]}... in cohort: {in_cohort}")
    print()

    profile_floor = similarity_floor_for_profile(profile)
    search_threshold = profile_floor
    if USE_SEMANTIC_STAGED_RETRIEVAL:
        search_threshold = max(0.50, profile_floor - staged_search_delta(profile))
    fusion_floor = fusion_score_floor_for_profile(profile)
    decomp["search_threshold"] = search_threshold
    print(f"search_threshold={search_threshold:.3f} profile_floor={profile_floor:.3f} fusion_floor={fusion_floor:.3f}")
    print()

    col, _ = get_semantic_chroma_collection()
    sub_results = []
    print("=== Per sub-query hits for targets ===")
    for sq in decomp["sub_queries"]:
        hits = hybrid(
            sq["query"],
            search_threshold,
            candidate_message_ids=msg_ids,
            allowed_user_ids=allowed,
            lenders=lenders,
            chroma_collection=col,
            embedding_fn=default_embedding_fn,
        )
        sub_results.append(
            {
                "sub_query_id": sq["id"],
                "sub_query_text": sq["query"],
                "weight": sq["weight"],
                "dimension": sq.get("dimension"),
                "hits": hits,
            }
        )
        print(f"\n[{sq['id']}] w={sq['weight']:.2f} {sq['query'][:50]}")
        for tid in TARGET_IDS:
            user_hits = [h for h in hits if h.get("user_id") == tid]
            if user_hits:
                h = max(user_hits, key=lambda x: x["score"])
                print(f"  {tid[:8]} score={h['score']} rrf={h.get('rrf_score')} text={h.get('turn_text','')[:80]}...")
            else:
                print(f"  {tid[:8]} NOT in sub-query hits")

    fused = fuse_results(
        sub_results,
        decomp,
        fusion_mode="union",
        min_similarity=search_threshold,
        fusion_score_floor=fusion_floor,
    )
    print("\n=== After fusion ===")
    for tid in TARGET_IDS:
        u = next((x for x in fused if x["user_id"] == tid), None)
        if u:
            print(f"  {tid[:8]} final_score={u['final_score']} match_count={u.get('match_count')}")
        else:
            print(f"  {tid[:8]} NOT in fused list (fusion_floor={fusion_floor})")

    before = [dict(u) for u in fused]
    kept, rmeta = rerank_and_filter_users(
        QUERY,
        fused,
        decomposition=decomp,
        metadata_filters=meta,
        soft_fallback=False,
    )
    print("\n=== After rerank + precision gate ===")
    print(f"adaptive_floor={rmeta.get('adaptive_floor')} precision={rmeta.get('precision_gate')}")
    for tid in TARGET_IDS:
        u = next((x for x in before if x["user_id"] == tid), None)
        k = next((x for x in kept if x["user_id"] == tid), None)
        if u:
            print(
                f"  {tid[:8]} pre-gate: final={u.get('final_score')} rerank={u.get('rerank_score')}"
            )
        else:
            print(f"  {tid[:8]} not in pre-rerank list")
        print(f"  {tid[:8]} passed final: {k is not None}")

    print("\n=== Full pipeline ===")
    out = run_semantic_pipeline(QUERY, gemini_client=client)
    print(f"total_found={out.get('total_found')}")
    debug = (out.get("decomposition") or {}).get("retrieval_debug") or {}
    for tid in TARGET_IDS:
        rej = [r for r in debug.get("rejection_reasons") or [] if r.get("user_id") == tid]
        if rej:
            print(f"  {tid[:8]} rejected: {rej[0]}")
        elif any(u.get("user_id") == tid for u in out.get("users") or []):
            u = next(u for u in out["users"] if u["user_id"] == tid)
            print(f"  {tid[:8]} IN RESULTS score={u.get('final_score')} rerank={u.get('rerank_score')}")
        else:
            print(f"  {tid[:8]} not in results and no rejection entry")


if __name__ == "__main__":
    main()

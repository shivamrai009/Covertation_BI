"""Pure semantic retrieval: LLM decomposition → parallel vector search → score fusion."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, TypedDict

import numpy as np

from src.config import (
    HEAVY_SUBQUERY_WEIGHT,
    USE_NEO4J,
    effective_min_similarity_threshold,
    embedding_uses_gemini,
    gemini_api_key,
)
logger = logging.getLogger(__name__)

_gemini_client = None
_financial_pattern_cache: re.Pattern | None = None


def is_domain_relevant(query: str) -> bool:
    global _financial_pattern_cache
    if _financial_pattern_cache is None:
        from src.entities.lender_registry import financial_domain_pattern

        _financial_pattern_cache = financial_domain_pattern()
    if _financial_pattern_cache.search(query):
        return True
    from src.intent.classify_intent import classify_intent

    intent = classify_intent(query)
    return bool(intent.product or intent.topics)


def _decomposer_lender_list() -> str:
    from src.entities.lender_registry import canonical_lenders

    return ", ".join(canonical_lenders())

NUMERICAL_PATTERNS = [
    r"\b(score|cibil|credit)\b.{0,30}\b(less than|below|under|above|over|greater than|more than|between)\b.{0,15}\d+",
    r"\d+.{0,15}\b(score|cibil|credit)\b",
    r"\b(below|above|under|over)\s+\d+\b",
    r"\bscore\s+(of\s+)?\d+\b",
    r"\b(low|poor|bad)\s+(credit\s+score|cibil|score)\b",
    r"\b(high|good|excellent)\s+(credit\s+score|cibil|score)\b",
    r"\bhow many.{0,20}(score|cibil)\b",
    r"\bcount.{0,20}(score|cibil)\b",
    r"\b(score|cibil).{0,20}(kam|zyada|se kam|se zyada|neeche|upar)\b",
    r"\b(kam|low|kharab)\s+(score|cibil)\b",
]

COMPARATIVE_PATTERNS = [
    r"\bwhich\s+(lender|bank|product)\b",
    r"\b(most|least)\s+(common|complaints|issues|users)\b",
    r"\btop\s+\d+\b",
    r"\branked?\s+by\b",
    r"\bcompare\b",
    r"\bbreakdown\s+by\b",
]

FUNNEL_PATTERNS = [
    r"\band\s+then\b",
    r"\bfollowed\s+by\b",
    r"\bthen\s+(asked|said|mentioned)\b",
    r"\bphir\b",
    r"\buske\s+baad\b",
]

DECOMPOSER_PROMPT = """
You are a query decomposer for a customer conversation analytics system.
The database contains customer chat messages (in English, Hindi, Hinglish, Telugu)
about financial products: loans, credit cards, EMI, credit scores, lenders.

Known lender entity names (use exactly these canonical spellings when mentioned):
{{LENDER_LIST}}

Given a user's analytics query, decompose it into 2-5 atomic sub-queries.
Each sub-query must be a natural language phrase that can be independently
embedded and searched against customer message text.

Rules:
- Each sub-query targets ONE semantic dimension of the original query
- Write sub-queries as if they are customer messages or topics
  (not as instructions — they will be embedded and compared to chat text)
- Assign a weight 0.0-1.0 to each sub-query (weights must sum to 1.0)
- Higher weight = more central to the original query's intent
- Set threshold between 0.62 and 0.72 for broad product queries (prefer recall)
- For lender-specific queries use 0.72–0.78
- Sub-queries are PARAPHRASES of the same intent (e.g. home loan / mortgage / housing loan) — NOT independent AND conditions
- Extract structured entities explicitly mentioned in the query
- entities.lenders: list of lender names from the known list only (empty if none)
- entities.topics: short snake_case topic hints if clearly stated (optional)

Respond ONLY in JSON, no markdown, no explanation:
{
  "original_query": "",
  "language": "english|hindi|hinglish|telugu|mixed",
  "intent_summary": "",
  "threshold": 0.75,
  "entities": {
    "lenders": [],
    "topics": []
  },
  "sub_queries": [
    {"id": 1, "query": "", "weight": 0.5, "dimension": ""},
    {"id": 2, "query": "", "weight": 0.3, "dimension": ""},
    {"id": 3, "query": "", "weight": 0.2, "dimension": ""}
  ]
}
"""

COMPARATIVE_DECOMPOSER_NOTE = """
For comparative/ranking queries, generate sub-queries about the ISSUE or BEHAVIOR only.
Do NOT generate sub-queries about lender identification — lender grouping is done separately via metadata.
"""


class MetadataFilters(TypedDict, total=False):
    """Hard graph / metadata filters applied before vector search."""

    lender: str
    lenders: list[str]
    topics: list[str]


def detect_query_type(query: str) -> str:
    """
    Returns: 'numerical' | 'comparative' | 'funnel' | 'semantic'
    Called BEFORE Gemini decomposition to route correctly.
    """
    q = query.lower()
    if any(re.search(p, q, re.IGNORECASE) for p in NUMERICAL_PATTERNS):
        return "numerical"
    if any(re.search(p, q, re.IGNORECASE) for p in COMPARATIVE_PATTERNS):
        return "comparative"
    if any(re.search(p, q, re.IGNORECASE) for p in FUNNEL_PATTERNS):
        return "funnel"
    return "semantic"


def _fallback_decomposition(query: str) -> dict:
    return {
        "original_query": query,
        "language": "english",
        "intent_summary": query,
        "threshold": effective_min_similarity_threshold(),
        "entities": {"lenders": [], "topics": []},
        "sub_queries": [
            {"id": 1, "query": query, "weight": 1.0, "dimension": "original query"},
        ],
    }


def _canonical_lenders(raw_names: list[str]) -> list[str]:
    """Map free-text lender mentions to canonical IDs via alias registry."""
    from src.entities.lender_registry import normalize_lenders_list
    from src.metadata import detect_lenders, load_taxonomy

    load_taxonomy()
    out = normalize_lenders_list([str(n) for n in raw_names if str(n).strip()])
    for detected in detect_lenders(" ".join(raw_names)):
        if detected not in out:
            out.append(detected)
    return out


def extract_metadata_filters(query: str, decomposition: dict) -> MetadataFilters:
    """
    Structured entities for hard graph filtering (LLM + regex fallback).
    """
    entities = decomposition.get("entities") or {}
    llm_lenders = _canonical_lenders(list(entities.get("lenders") or []))
    regex_lenders = _canonical_lenders(detect_lenders_from_query(query))
    lenders = list(dict.fromkeys(llm_lenders + regex_lenders))
    from src.intent.taxonomy import valid_topic_keys

    topics = valid_topic_keys(list(entities.get("topics") or []))

    filters: MetadataFilters = {}
    if lenders:
        filters["lenders"] = lenders
        filters["lender"] = lenders[0]
    if topics:
        filters["topics"] = topics
    return filters


def detect_lenders_from_query(query: str) -> list[str]:
    from src.entities.lender_registry import normalize_lender_mentions
    from src.metadata import detect_lenders, load_taxonomy

    load_taxonomy()
    found = list(normalize_lender_mentions(query))
    for detected in detect_lenders(query):
        if detected not in found:
            found.append(detected)
    return found


def _normalize_decomposition(data: dict, query: str) -> dict:
    sub_queries = data.get("sub_queries") or []
    if not sub_queries:
        return _fallback_decomposition(query)
    normalized = []
    for i, sq in enumerate(sub_queries, start=1):
        normalized.append(
            {
                "id": int(sq.get("id") or i),
                "query": str(sq.get("query") or query).strip(),
                "weight": float(sq.get("weight") or 0),
                "dimension": str(sq.get("dimension") or "semantic"),
            }
        )
    total_w = sum(s["weight"] for s in normalized)
    if total_w <= 0:
        w = 1.0 / len(normalized)
        for s in normalized:
            s["weight"] = w
    elif abs(total_w - 1.0) > 0.01:
        for s in normalized:
            s["weight"] = s["weight"] / total_w
    from src.retrieval_core.query_profile import (
        detect_retrieval_profile,
        similarity_floor_for_profile,
    )

    profile = detect_retrieval_profile(query, decomposition=data)
    floor = similarity_floor_for_profile(profile)
    threshold = float(data.get("threshold") or floor)
    # Do not force LLM threshold above profile floor (was killing recall)
    threshold = max(floor * 0.95, min(0.85, threshold))
    entities = data.get("entities") or {}
    return {
        "original_query": str(data.get("original_query") or query),
        "language": str(data.get("language") or "english"),
        "intent_summary": str(data.get("intent_summary") or query),
        "threshold": threshold,
        "entities": {
            "lenders": list(entities.get("lenders") or []),
            "topics": list(entities.get("topics") or []),
        },
        "sub_queries": normalized,
    }


def _parse_gemini_json(text: str) -> dict | None:
    cleaned = (text or "").strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _ensure_gemini_client():
    """Lazy singleton google.genai Client (no google.generativeai)."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client
    api_key = gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai as _genai

        _gemini_client = _genai.Client(api_key=api_key)
        return _gemini_client
    except Exception as exc:
        logger.warning("Gemini client unavailable: %s", exc)
        return None


def get_gemini_client():
    """Return google.genai Client for decomposition, or None if unavailable."""
    return _ensure_gemini_client()


def detect_fusion_mode(
    query: str,
    decomposition: dict,
    *,
    metadata_filters: dict | None = None,
) -> str:
    """
    Soft weighted union by default. Conjunctive only for explicit multi-step funnels.
    """
    from src.config import SEMANTIC_DEFAULT_FUSION_MODE
    from src.retrieval_core.query_profile import (
        default_fusion_mode,
        detect_retrieval_profile,
    )

    profile = detect_retrieval_profile(
        query,
        decomposition=decomposition,
        metadata_filters=metadata_filters,
    )
    mode = default_fusion_mode(profile)
    if SEMANTIC_DEFAULT_FUSION_MODE in ("union", "conjunctive"):
        # Env override unless funnel forces conjunctive
        if profile != "funnel":
            mode = SEMANTIC_DEFAULT_FUSION_MODE
    return mode


def decompose_query(
    query: str,
    gemini_client=None,
    *,
    comparative: bool = False,
) -> dict:
    """Break a user query into weighted atomic sub-queries via Gemini."""
    client = gemini_client or _ensure_gemini_client()
    if not client:
        return _fallback_decomposition(query)

    prompt = DECOMPOSER_PROMPT.replace("{{LENDER_LIST}}", _decomposer_lender_list())
    if comparative:
        prompt += COMPARATIVE_DECOMPOSER_NOTE
    prompt += f"\n\nInput: {query}"
    try:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_PLANNER_MODEL", "gemini-2.0-flash-lite"),
            contents=prompt,
            config={"temperature": 0},
        )
        data = _parse_gemini_json(response.text or "")
        if not data:
            return _fallback_decomposition(query)
        return _normalize_decomposition(data, query)
    except Exception as exc:
        logger.warning("Query decomposition failed, using fallback: %s", exc)
        return _fallback_decomposition(query)


def get_semantic_chroma_collection():
    """
    Return Chroma collection matching EMBEDDING_BACKEND (e5 vs gemini dimensions).
    Never mixes user_turns_v1 (384-d) with user_turns_gemini_v1 (768-d).
    """
    from src.config import chroma_user_turn_collection_name, embedding_uses_gemini
    from src.retrieval_v2.dense import get_user_turn_collection

    name = chroma_user_turn_collection_name()
    col = get_user_turn_collection(name)
    if col.count() > 0:
        return col, name

    if embedding_uses_gemini():
        logger.warning(
            "Chroma collection %s is empty — run: python scripts/10_reindex_chroma_user_turns.py",
            name,
        )
        return col, name

    from src.indexing import COLLECTION_NAME, get_chroma_collection

    legacy = get_chroma_collection()
    if legacy.count() > 0:
        logger.warning(
            "Falling back to %s (e5 chunks); for gemini set EMBEDDING_BACKEND=gemini and reindex",
            COLLECTION_NAME,
        )
        return legacy, COLLECTION_NAME
    return col, name


def _lender_list_from_filters(metadata_filters: MetadataFilters | None) -> list[str]:
    if not metadata_filters:
        return []
    lenders = list(metadata_filters.get("lenders") or [])
    primary = (metadata_filters.get("lender") or "").strip()
    if primary and primary not in lenders:
        lenders = [primary, *lenders]
    return [l for l in lenders if l]


def allowed_user_ids_for_lenders(metadata_filters: MetadataFilters | None) -> set[str] | None:
    """
    user_ids tied to required lender(s): metadata tags and/or lender name in message text.
    Returns None if no lender constraint; empty set if constraint matches nobody.
    """
    lenders = _lender_list_from_filters(metadata_filters)
    if not lenders:
        return None

    from src.config import SEMANTIC_EXPAND_LENDER_COHORT_FROM_MESSAGES
    from src.db import db_session
    from src.entities.lender_registry import expand_lender_sql_patterns

    allowed: set[str] = set()
    lender_filter = "TRIM(lenders) != '' AND TRIM(lenders) != '[]'"
    with db_session() as conn:
        for lender in lenders:
            for term in expand_lender_sql_patterns(lender):
                pattern = f"%{term}%"
                for row in conn.execute(
                    f"""
                    SELECT DISTINCT user_id FROM user_turns
                    WHERE {lender_filter}
                      AND (lenders = ? OR lenders LIKE ? OR lenders LIKE ? OR lenders LIKE ?)
                    """,
                    (term, pattern, f"{term},%", f"%,{term},%"),
                ).fetchall():
                    allowed.add(row["user_id"])
                for row in conn.execute(
                    f"""
                    SELECT DISTINCT user_id FROM chunks
                    WHERE {lender_filter}
                      AND (lenders = ? OR lenders LIKE ? OR lenders LIKE ? OR lenders LIKE ?)
                    """,
                    (term, pattern, f"{term},%", f"%,{term},%"),
                ).fetchall():
                    allowed.add(row["user_id"])
                if SEMANTIC_EXPAND_LENDER_COHORT_FROM_MESSAGES:
                    for row in conn.execute(
                        """
                        SELECT DISTINCT user_id FROM messages
                        WHERE TRIM(COALESCE(text, '')) != ''
                          AND LOWER(text) LIKE LOWER(?)
                        """,
                        (pattern,),
                    ).fetchall():
                        allowed.add(row["user_id"])
    return allowed


def default_embedding_fn(text: str) -> list[float]:
    """Query embedding for active Chroma backend (E5 or Gemini)."""
    from src.config import embedding_uses_gemini
    from src.retrieval_v2.embeddings import embed_query as v2_embed_query

    q = text.strip()
    if q.startswith("query:"):
        q = q[6:].strip()
    if not embedding_uses_gemini() and not q.lower().startswith("query:"):
        q = f"query: {q}"
    vec = v2_embed_query(q)
    if isinstance(vec, np.ndarray):
        return vec.astype(np.float32).tolist()
    return list(vec)


def _hit_matches_lender(
    meta: dict,
    lenders: list[str],
    *,
    lender_cohort_prefiltered: bool = False,
) -> bool:
    """
    When user_ids are already SQL pre-filtered for lender, do not require lender
    on Chroma metadata (user_turns often lack lenders tags; chunks table has them).
    """
    if not lenders:
        return True
    if lender_cohort_prefiltered:
        return True
    raw = (meta.get("lenders") or "").strip()
    if not raw:
        return False
    found = {p.strip() for p in raw.split(",") if p.strip()}
    return bool(found & set(lenders))


def search_sub_query(
    sub_query: str,
    threshold: float,
    embedding_fn: Callable[[str], list[float]],
    chroma_collection,
    *,
    metadata_filters: MetadataFilters | None = None,
    allowed_user_ids: set[str] | None = None,
) -> list[dict]:
    """Embed sub_query, search Chroma, return one best hit per user above similarity floor."""
    from src.config import USE_SEMANTIC_STAGED_RETRIEVAL

    global_floor = effective_min_similarity_threshold()
    if USE_SEMANTIC_STAGED_RETRIEVAL and threshold < global_floor:
        floor = threshold
    else:
        floor = max(threshold, global_floor)
    lenders = _lender_list_from_filters(metadata_filters)
    lender_cohort = bool(lenders and allowed_user_ids is not None)

    if allowed_user_ids is not None and len(allowed_user_ids) == 0:
        return []

    try:
        coll_count = chroma_collection.count()
    except Exception:
        coll_count = 0
    if coll_count == 0:
        return []

    from src.config import semantic_chroma_neighbors_to_fetch

    try:
        query_embedding = embedding_fn(sub_query)
    except Exception as exc:
        logger.warning("Query embedding failed for sub-query; skipping: %s", exc)
        return []
    n_fetch = semantic_chroma_neighbors_to_fetch(coll_count)
    if n_fetch < 1:
        return []

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_fetch,
        # Chroma 0.5+: ids are always returned; "ids" is not a valid include item
        "include": ["documents", "metadatas", "distances"],
    }
    if allowed_user_ids is not None:
        uid_list = list(allowed_user_ids)
        if len(uid_list) <= 5000:
            query_kwargs["where"] = {"user_id": {"$in": uid_list}}

    try:
        results = chroma_collection.query(**query_kwargs)
    except Exception as exc:
        logger.warning("Chroma query failed: %s", exc)
        return []
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]
    ids = (results.get("ids") or [[]])[0]
    if not ids:
        return []

    best_by_user: dict[str, dict] = {}
    for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        uid = meta.get("user_id")
        if not uid:
            continue
        if allowed_user_ids is not None and uid not in allowed_user_ids:
            continue
        cosine_score = 1.0 - float(dist)
        if cosine_score < floor:
            continue
        if not _hit_matches_lender(meta, lenders, lender_cohort_prefiltered=lender_cohort):
            continue
        hit_lender = (meta.get("lenders") or "").split(",")[0].strip() or None
        if not hit_lender and lenders:
            hit_lender = lenders[0]
        hit = {
            "user_id": uid,
            "turn_text": doc,
            "score": round(cosine_score, 4),
            "chunk_id": meta.get("chunk_id") or doc_id,
            "lender": hit_lender,
        }
        prev = best_by_user.get(uid)
        if prev is None or hit["score"] > prev["score"]:
            best_by_user[uid] = hit
    return list(best_by_user.values())


def fuse_results(
    sub_query_results: list[dict],
    decomposition: dict,
    *,
    fusion_mode: str = "union",
    min_similarity: float | None = None,
    fusion_score_floor: float | None = None,
) -> list[dict]:
    """
    Soft weighted fusion: final_score = sum(weight_i * hit_score_i).

    union (default): keep users with final_score >= fusion_score_floor.
    conjunctive: only for explicit funnel queries — all heavy sub-queries must match.
    """
    from src.config import SEMANTIC_DEFAULT_FUSION_MODE
    from src.retrieval_core.query_profile import fusion_score_floor_for_profile

    default_mode = SEMANTIC_DEFAULT_FUSION_MODE if SEMANTIC_DEFAULT_FUSION_MODE in (
        "union",
        "conjunctive",
    ) else "union"
    mode = fusion_mode if fusion_mode in ("conjunctive", "union") else default_mode
    heavy_ids = {
        sq["sub_query_id"]
        for sq in sub_query_results
        if float(sq.get("weight") or 0) >= HEAVY_SUBQUERY_WEIGHT
        and str(sq.get("dimension") or "") != "synonym_expansion"
    }

    profile = decomposition.get("retrieval_profile") or "broad_semantic"
    score_floor = (
        fusion_score_floor
        if fusion_score_floor is not None
        else fusion_score_floor_for_profile(str(profile))
    )
    per_hit_floor = (
        min_similarity
        if min_similarity is not None
        else effective_min_similarity_threshold() * 0.85
    )
    intent = decomposition.get("intent") or {}
    product_intent = intent.get("product")
    require_product = bool(decomposition.get("require_product_evidence"))
    min_product_contribution = 0.08

    user_scores: dict[str, dict[str, Any]] = {}
    for sq in sub_query_results:
        w = float(sq["weight"])
        sq_id = sq["sub_query_id"]
        sq_text = str(sq.get("sub_query_text") or "")
        from src.retrieval_core.synonym_expansion import is_product_bearing_subquery

        product_bearing = is_product_bearing_subquery(sq_text, product_intent)
        for hit in sq.get("hits") or []:
            uid = hit.get("user_id")
            score = float(hit.get("score") or 0)
            if not uid or score < per_hit_floor:
                continue
            if uid not in user_scores:
                user_scores[uid] = {
                    "score_sum": 0.0,
                    "product_score_sum": 0.0,
                    "product_subquery_hits": 0,
                    "best_score": 0.0,
                    "best_turn": "",
                    "chunk_id": "",
                    "lender": "",
                    "retrieval": "",
                    "rrf_score": None,
                    "sub_queries_matched": [],
                    "matched_subquery_ids": set(),
                }
            user_scores[uid]["score_sum"] += w * score
            if product_bearing:
                user_scores[uid]["product_score_sum"] += w * score
                user_scores[uid]["product_subquery_hits"] += 1
            user_scores[uid]["matched_subquery_ids"].add(sq_id)
            if score > user_scores[uid]["best_score"]:
                user_scores[uid]["best_score"] = score
                user_scores[uid]["best_turn"] = hit.get("turn_text") or ""
                user_scores[uid]["chunk_id"] = hit.get("chunk_id") or ""
                hit_lender = (hit.get("lender") or "").strip()
                if hit_lender and hit_lender not in ("Unknown", "[]"):
                    user_scores[uid]["lender"] = hit_lender.split(",")[0].strip()
                if hit.get("retrieval"):
                    user_scores[uid]["retrieval"] = hit["retrieval"]
                if hit.get("rrf_score") is not None:
                    user_scores[uid]["rrf_score"] = hit["rrf_score"]
            user_scores[uid]["sub_queries_matched"].append(
                {
                    "sub_query_id": sq_id,
                    "score": hit["score"],
                    "weight": w,
                }
            )

    fused: list[dict] = []
    for uid, data in user_scores.items():
        final = float(data["score_sum"])
        if mode == "conjunctive":
            if heavy_ids and not heavy_ids.issubset(data["matched_subquery_ids"]):
                continue
            if final < score_floor:
                continue
        else:
            # Soft union: weighted aggregate only (no all-subquery requirement)
            if final < score_floor:
                continue
            require_product_fusion = require_product and not decomposition.get(
                "product_cohort_prefiltered"
            )
            if require_product_fusion:
                product_sum = float(data.get("product_score_sum") or 0)
                product_hits = int(data.get("product_subquery_hits") or 0)
                if product_hits == 0 or product_sum < min_product_contribution:
                    continue
        entry: dict[str, Any] = {
            "user_id": uid,
            "final_score": round(final, 4),
            "best_turn_text": data["best_turn"],
            "chunk_id": data["chunk_id"],
            "sub_queries_matched": data["sub_queries_matched"],
            "match_count": len(data["matched_subquery_ids"]),
            "fusion_mode": mode,
        }
        if data.get("lender"):
            entry["lender"] = data["lender"]
        if data.get("retrieval"):
            entry["retrieval"] = data["retrieval"]
        if data.get("rrf_score") is not None:
            entry["rrf_score"] = data["rrf_score"]
        fused.append(entry)
    return sorted(fused, key=lambda x: x["final_score"], reverse=True)


def run_semantic_pipeline(
    query: str,
    gemini_client=None,
    embedding_fn: Callable[[str], list[float]] | None = None,
    chroma_collection=None,
    top_k: int | None = None,
    *,
    use_neo4j: bool | None = None,
    fusion_mode: str | None = None,
    decomposition: dict | None = None,
) -> dict:
    """Main entry: decompose → parallel search → fuse → ranked users."""
    from src.config import semantic_result_limit

    result_limit = top_k if top_k is not None and top_k > 0 else semantic_result_limit()
    if not is_domain_relevant(query):
        return {
            "users": [],
            "total_found": 0,
            "decomposition": {
                "original_query": query,
                "intent_summary": "Query too vague — no financial domain terms detected.",
                "language": "english",
                "threshold": 0.68,
                "sub_queries": [],
            },
            "zero_hit": True,
            "vague_query": True,
            "route_reason": "No financial domain terms in query",
        }

    use_graph = use_neo4j if use_neo4j is not None else USE_NEO4J
    chroma_collection_name = ""

    if not use_graph:
        if chroma_collection is None:
            chroma_collection, chroma_collection_name = get_semantic_chroma_collection()
        if embedding_fn is None:
            embedding_fn = default_embedding_fn
        from src.config import EMBEDDING_BACKEND, embedding_dimension

        logger.info(
            "Semantic retrieval: Chroma=%s backend=%s dim=%d floor=%.2f",
            chroma_collection_name or "unknown",
            EMBEDDING_BACKEND,
            embedding_dimension(),
            effective_min_similarity_threshold(),
        )
    else:
        logger.warning(
            "Neo4j retrieval requested but VECTOR_BACKEND may be chroma; check .env"
        )

    from src.entities.lender_registry import is_known_lender_in_dataset, normalize_lenders_list
    from src.intent.classify_intent import classify_intent
    from src.query_understanding.rewrite import rewrite_query
    from src.retrieval_core.cohort import (
        allowed_user_ids_for_product,
        allowed_user_ids_for_topics,
        intersect_user_sets,
        message_ids_for_users,
    )

    rewrite = rewrite_query(query, decomposition)
    decompose_input = rewrite.get("enriched_query") or query

    if decomposition is None:
        decomposition = decompose_query(decompose_input, gemini_client)
    elif not decomposition.get("sub_queries"):
        decomposition = decompose_query(decompose_input, gemini_client)

    decomposition["query_rewrite"] = rewrite

    intent = classify_intent(query, decomposition)
    decomposition["intent"] = {
        "product": intent.product,
        "topics": intent.topics,
        "confidence": intent.confidence,
        "source": intent.source,
    }

    metadata_filters = extract_metadata_filters(query, decomposition)
    from src.intent.taxonomy import valid_topic_keys

    lenders_requested_early = bool(_lender_list_from_filters(metadata_filters))
    intent_topics = valid_topic_keys(intent.topics)
    if intent_topics and (intent.product or intent.confidence >= 0.5):
        merged_topics = list(
            dict.fromkeys(list(metadata_filters.get("topics") or []) + intent_topics)
        )
        decomposition.setdefault("entities", {})["topics"] = merged_topics
        # With lender filter, do not SQL-restrict to topic tags (HDFC+home loan often
        # appears in assistant text while user_turns.topics stay loan_account_query).
        if not lenders_requested_early:
            metadata_filters["topics"] = merged_topics

    decomposition["metadata_filters"] = metadata_filters

    from src.retrieval_core.query_profile import (
        detect_retrieval_profile,
        similarity_floor_for_profile,
        staged_search_delta,
    )
    from src.retrieval_core.synonym_expansion import augment_sub_queries

    retrieval_profile = detect_retrieval_profile(
        query,
        decomposition=decomposition,
        metadata_filters=metadata_filters,
    )
    decomposition["retrieval_profile"] = retrieval_profile
    decomposition = augment_sub_queries(decomposition, query)

    if fusion_mode is None:
        fusion_mode = detect_fusion_mode(
            query, decomposition, metadata_filters=metadata_filters
        )

    lenders_requested = _lender_list_from_filters(metadata_filters)
    if intent.product and lenders_requested:
        decomposition["require_product_evidence"] = True

    if lenders_requested:
        unknown = [l for l in lenders_requested if not is_known_lender_in_dataset(l)]
        if unknown:
            return {
                "users": [],
                "total_found": 0,
                "zero_hit": True,
                "decomposition": decomposition,
                "route_reason": (
                    f"Unknown lender(s): {unknown}. Not found in dataset."
                ),
            }

    lender_user_ids = (
        None if use_graph else allowed_user_ids_for_lenders(metadata_filters)
    )
    product_user_ids = None
    topic_user_ids = None
    if not use_graph and intent.product and lenders_requested and lender_user_ids is not None:
        from src.retrieval_core.cohort import cohort_user_ids_lender_and_product

        topic_keys = list(intent.topics or [])
        if not topic_keys:
            from src.intent.taxonomy import product_topics

            topic_keys = product_topics(intent.product)
        combined, cohort_stats = cohort_user_ids_lender_and_product(
            lender_user_ids=lender_user_ids,
            product_id=intent.product,
            topic_keys=topic_keys,
        )
        decomposition["lender_product_cohort_stats"] = cohort_stats
        if combined:
            product_user_ids = combined
            decomposition["product_cohort_prefiltered"] = True
            topic_user_ids = None
        else:
            logger.warning(
                "Lender+product cohort empty for %s / %s; strict gates only",
                intent.product,
                lenders_requested,
            )
            decomposition["product_cohort_fallback"] = True
            product_user_ids = None
    elif not use_graph and intent.product and not lenders_requested:
        product_user_ids = allowed_user_ids_for_product(intent.product)
        if product_user_ids is not None and len(product_user_ids) > 0:
            decomposition["product_cohort_prefiltered"] = True
        topic_user_ids = allowed_user_ids_for_topics(
            metadata_filters.get("topics") or intent.topics
        )
    elif not use_graph and not lenders_requested:
        topic_user_ids = allowed_user_ids_for_topics(metadata_filters.get("topics"))
    elif lenders_requested and metadata_filters.get("topics") and not intent.product:
        decomposition["topic_cohort_skipped"] = "lender_query_uses_semantic_not_topic_sql"
    if intent.product and topic_user_ids is not None and len(topic_user_ids) == 0:
        logger.warning(
            "Topic cohort empty for %s (%s); falling back to semantic-only. "
            "Run: python scripts/05_backfill_metadata.py",
            intent.product,
            metadata_filters.get("topics"),
        )
        topic_user_ids = None
        decomposition["topic_cohort_fallback"] = True

    allowed_user_ids = intersect_user_sets(
        lender_user_ids, product_user_ids, topic_user_ids
    )
    candidate_message_ids = (
        None if use_graph else message_ids_for_users(allowed_user_ids)
    )
    decomposition["lender_cohort_prefiltered"] = bool(
        lenders_requested and lender_user_ids is not None
    )
    decomposition["topic_cohort_prefiltered"] = bool(
        topic_user_ids is not None and metadata_filters.get("topics")
    )

    if allowed_user_ids is not None:
        logger.info(
            "Cohort pre-filter: %d user_ids (lenders=%s, topics=%s)",
            len(allowed_user_ids),
            metadata_filters.get("lenders") or metadata_filters.get("lender"),
            metadata_filters.get("topics"),
        )

    from src.config import USE_SEMANTIC_STAGED_RETRIEVAL
    from src.retrieval_core.query_profile import fusion_score_floor_for_profile

    sub_query_results: list[dict] = []
    profile_floor = similarity_floor_for_profile(retrieval_profile)
    llm_threshold = float(decomposition.get("threshold") or profile_floor)
    search_threshold = max(profile_floor * 0.95, min(llm_threshold, 0.85))
    if USE_SEMANTIC_STAGED_RETRIEVAL:
        search_threshold = max(0.50, profile_floor - staged_search_delta(retrieval_profile))
        decomposition["staged_retrieval"] = True
        decomposition["broad_search_threshold"] = search_threshold
    decomposition["profile_similarity_floor"] = profile_floor
    decomposition["search_threshold"] = search_threshold
    fusion_floor = fusion_score_floor_for_profile(retrieval_profile)
    sub_queries_list = decomposition["sub_queries"]
    for sq_idx, sq in enumerate(sub_queries_list):
        if use_graph:
            from src.neo4j_retriever import search_sub_query as neo4j_search

            hits = neo4j_search(
                sq["query"],
                search_threshold,
                top_k=100,
                metadata_filters=metadata_filters,
            )
        else:
            from src.retrieval_core.hybrid_search import hybrid_search_sub_query

            hits = hybrid_search_sub_query(
                sq["query"],
                search_threshold,
                candidate_message_ids=candidate_message_ids,
                allowed_user_ids=allowed_user_ids,
                lenders=_lender_list_from_filters(metadata_filters),
                chroma_collection=chroma_collection,
                embedding_fn=embedding_fn,
                run_supplement=(
                    sq_idx == 0 and bool(_lender_list_from_filters(metadata_filters))
                ),
            )
        sub_query_results.append(
            {
                "sub_query_id": sq["id"],
                "sub_query_text": sq["query"],
                "weight": sq["weight"],
                "dimension": sq["dimension"],
                "hits_count": len(hits),
                "hits": hits,
            }
        )

    fused = fuse_results(
        sub_query_results,
        decomposition,
        fusion_mode=fusion_mode,
        min_similarity=search_threshold if USE_SEMANTIC_STAGED_RETRIEVAL else None,
        fusion_score_floor=fusion_floor,
    )
    fused_before_rerank = [dict(u) for u in fused]

    rerank_meta: dict = {}
    from src.retrieval_core.rerank_stage import rerank_and_filter_users
    from src.retrieval_core.retrieval_debug import build_retrieval_debug

    fused, rerank_meta = rerank_and_filter_users(
        query,
        fused,
        decomposition=decomposition,
        metadata_filters=metadata_filters,
        soft_fallback=False,
    )
    decomposition["rerank_stage"] = rerank_meta
    decomposition["retrieval_debug"] = build_retrieval_debug(
        query=query,
        profile=retrieval_profile,
        fusion_mode=fusion_mode,
        sub_query_results=sub_query_results,
        fused_before_rerank=fused_before_rerank,
        fused_after=fused,
        rerank_meta=rerank_meta,
        search_threshold=search_threshold,
        fusion_floor=fusion_floor,
    )

    if result_limit is not None:
        fused = fused[:result_limit]
    zero_hit = len(fused) == 0
    if zero_hit:
        logger.info(
            "Semantic pipeline: 0 users after fusion+rerank (mode=%s, floor=%.2f)",
            fusion_mode,
            effective_min_similarity_threshold(),
        )

    sub_query_by_id = {sq["sub_query_id"]: sq for sq in sub_query_results}
    decomp_out = {
        **decomposition,
        "fusion_mode": fusion_mode,
        "retrieval_profile": retrieval_profile,
        "min_similarity_threshold": profile_floor,
        "sub_queries": [
            {
                "id": sq["id"],
                "query": sq["query"],
                "weight": sq["weight"],
                "dimension": sq["dimension"],
                "hits_count": sub_query_by_id.get(sq["id"], {}).get("hits_count", 0),
            }
            for sq in decomposition["sub_queries"]
        ],
    }

    return {
        "decomposition": decomp_out,
        "sub_query_results": [
            {k: v for k, v in sq.items() if k != "hits"} for sq in sub_query_results
        ],
        "users": fused,
        "total_found": len(fused),
        "zero_hit": zero_hit,
        "metadata_filters": metadata_filters,
        "retrieval_backend": "neo4j" if use_graph else "chroma",
        "chroma_collection": chroma_collection_name,
        "min_similarity_threshold": profile_floor,
        "fusion_mode": fusion_mode,
        "retrieval_profile": retrieval_profile,
        "retrieval_debug": decomposition.get("retrieval_debug"),
        "intent": decomposition.get("intent"),
        "query_rewrite": decomposition.get("query_rewrite"),
        "rerank_stage": rerank_meta,
    }

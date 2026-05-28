"""Shared configuration for Conversation BI PoC."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
TOPICS_CONFIG = CONFIG_DIR / "topics.yaml"
DB_PATH = PROJECT_ROOT / "chunks.db"
CHROMA_PATH = PROJECT_ROOT / ".chromadb"
CONVERSATIONS_JSON = DATA_DIR / "conversations.json"

# Embeddings: local E5 (384-d) or Gemini API (768-d)
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "e5").lower()  # e5 | gemini
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
GEMINI_EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
GEMINI_VECTOR_DIM = int(os.environ.get("GEMINI_VECTOR_DIM", "768"))
EMBEDDING_VERSION = os.environ.get(
    "EMBEDDING_VERSION",
    "gemini-embedding-001-v1" if EMBEDDING_BACKEND in ("gemini", "google") else "e5-small-v1",
)

# Chroma collection per embedding space (never mix dimensions in one collection)
CHROMA_COLLECTION_E5 = os.environ.get("CHROMA_COLLECTION_E5", "user_turns_v1")
CHROMA_COLLECTION_GEMINI = os.environ.get("CHROMA_COLLECTION_GEMINI", "user_turns_gemini_v1")


def embedding_uses_gemini() -> bool:
    return EMBEDDING_BACKEND in ("gemini", "google")


def chroma_user_turn_collection_name() -> str:
    """Active user-turn Chroma collection for current EMBEDDING_BACKEND."""
    if embedding_uses_gemini():
        return CHROMA_COLLECTION_GEMINI
    return CHROMA_COLLECTION_E5


def embedding_dimension() -> int:
    return GEMINI_VECTOR_DIM if embedding_uses_gemini() else 384

# Semantic chunking
SIMILARITY_THRESHOLD = 0.65
EXTREME_SIMILARITY_THRESHOLD = 0.45
SHORT_CONVERSATION_MAX_MESSAGES = 6
TIME_GAP_HOURS = 4
MAX_CHUNK_CHARS = 2400
MIN_CHUNK_MESSAGES = 2
# Use only user turns to detect topic boundaries (reduces assistant-boilerplate glue)
CHUNK_BOUNDARY_USER_ONLY = True

# Gemini — query planner ONLY (not answers, not chunking embeddings)
_PLACEHOLDER_KEYS = frozenset({"", "your_key_here", "changeme"})


def reload_env() -> None:
    """Reload .env so Streamlit picks up saved API key without full restart."""
    global GEMINI_API_KEY, GEMINI_PLANNER_MODEL, USE_LLM_FOR_ANSWER, USE_PURE_SEMANTIC
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=True)
    except ImportError:
        pass
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_PLANNER_MODEL = os.environ.get("GEMINI_PLANNER_MODEL", "gemini-2.5-flash")
    USE_LLM_FOR_ANSWER = os.environ.get("USE_LLM_FOR_ANSWER", "").lower() in (
        "1",
        "true",
        "yes",
    )
    USE_PURE_SEMANTIC = os.environ.get("USE_PURE_SEMANTIC", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def gemini_api_key() -> str: 
    key = (GEMINI_API_KEY or "").strip()
    if key.lower() in _PLACEHOLDER_KEYS:
        return ""
    return key


reload_env()

# Topic tagging: regex (topics.yaml) + multilingual E5 prototype similarity
USE_TOPIC_EMBEDDINGS = os.environ.get("USE_TOPIC_EMBEDDINGS", "1").lower() not in (
    "0",
    "false",
    "no",
)
TOPIC_EMBEDDING_THRESHOLD = float(os.environ.get("TOPIC_EMBEDDING_THRESHOLD", "0.52"))
TOPIC_EMBEDDING_MAX_PER_CHUNK = int(os.environ.get("TOPIC_EMBEDDING_MAX_PER_CHUNK", "2"))
TOPIC_EMBEDDING_MARGIN = float(os.environ.get("TOPIC_EMBEDDING_MARGIN", "0.04"))

# Retrieval (legacy chunk index)
TOP_K_CHUNKS = int(os.environ.get("TOP_K_CHUNKS", "30"))  # cap for broad semantic-only queries
LIST_USER_LIMIT = int(os.environ.get("LIST_USER_LIMIT", "5000"))  # 0 = up to 10000 when SQL filters match
MIN_USER_RELEVANCE_SCORE = float(os.environ.get("MIN_USER_RELEVANCE_SCORE", "0.26"))
RELATIVE_SCORE_RATIO = float(os.environ.get("RELATIVE_SCORE_RATIO", "0.78"))
VECTOR_WEIGHT = 0.7
METADATA_WEIGHT = 0.3
MAX_CANDIDATE_RANK = int(os.environ.get("MAX_CANDIDATE_RANK", "800"))

# Hybrid Retrieval V2 (user-turn index + BM25 + dense + RRF + rerank)
USE_RETRIEVAL_V2 = os.environ.get("USE_RETRIEVAL_V2", "0").lower() in ("1", "true", "yes")
ALLOW_FILTER_RELAXATION_V2 = os.environ.get("ALLOW_FILTER_RELAXATION_V2", "0").lower() in (
    "1",
    "true",
    "yes",
)
RETRIEVAL_EMBEDDING_MODEL = os.environ.get(
    "RETRIEVAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)
RETRIEVAL_EMBEDDING_VERSION = os.environ.get("RETRIEVAL_EMBEDDING_VERSION", "v2-e5-small")
RERANKER_MODEL = os.environ.get(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RRF_K = int(os.environ.get("RRF_K", "60"))
BM25_TOP_K = int(os.environ.get("BM25_TOP_K", "200"))
DENSE_TOP_K = int(os.environ.get("DENSE_TOP_K", "200"))
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "50"))
RERANK_TOP_N = int(os.environ.get("RERANK_TOP_N", "50"))
BM25_CACHE_PATH = PROJECT_ROOT / ".cache" / "bm25_user_turns.pkl"
RRF_WEIGHT = float(os.environ.get("RRF_WEIGHT", "0.45"))
RERANK_WEIGHT = float(os.environ.get("RERANK_WEIGHT", "0.45"))
RECENCY_WEIGHT = float(os.environ.get("RECENCY_WEIGHT", "0.08"))
MULTI_HIT_BOOST = float(os.environ.get("MULTI_HIT_BOOST", "0.05"))
RECENCY_HALF_LIFE_DAYS = float(os.environ.get("RECENCY_HALF_LIFE_DAYS", "14"))
MIN_DENSE_SCORE = float(os.environ.get("MIN_DENSE_SCORE", "0.25"))
MIN_RRF_SCORE = float(os.environ.get("MIN_RRF_SCORE", "0.008"))
MIN_RERANK_SCORE = float(os.environ.get("MIN_RERANK_SCORE", "0.28"))

# Answers: evidence-only template by default (no LLM hallucination risk)
USE_LLM_FOR_ANSWER = os.environ.get("USE_LLM_FOR_ANSWER", "").lower() in ("1", "true", "yes")

# Pure semantic pipeline: LLM decomposition + vector search only (no SQL/keyword filters)
USE_PURE_SEMANTIC = os.environ.get("USE_PURE_SEMANTIC", "0").lower() in ("1", "true", "yes")

# Pure semantic guardrails (anti-hallucination)
MIN_SIMILARITY_THRESHOLD = float(os.environ.get("MIN_SIMILARITY_THRESHOLD", "0.75"))
GEMINI_MIN_SIMILARITY_THRESHOLD = float(
    os.environ.get("GEMINI_MIN_SIMILARITY_THRESHOLD", "0.68")
)
# Query-profile floors (broad semantic vs lender-specific)
GEMINI_BROAD_MIN_SIMILARITY = float(os.environ.get("GEMINI_BROAD_MIN_SIMILARITY", "0.62"))
GEMINI_LENDER_MIN_SIMILARITY = float(os.environ.get("GEMINI_LENDER_MIN_SIMILARITY", "0.72"))
# Default fusion: union = soft weighted sum; conjunctive only for explicit funnels
SEMANTIC_DEFAULT_FUSION_MODE = os.environ.get("SEMANTIC_DEFAULT_FUSION_MODE", "union").lower()
HEAVY_SUBQUERY_WEIGHT = float(os.environ.get("HEAVY_SUBQUERY_WEIGHT", "0.25"))
# Cap fused semantic users returned (0 = no cap — all users passing floor + fusion)
SEMANTIC_TOP_K = int(os.environ.get("SEMANTIC_TOP_K", "0"))
# Max Chroma neighbors scored per sub-query (0 = entire collection)
SEMANTIC_CHROMA_FETCH_CAP = int(os.environ.get("SEMANTIC_CHROMA_FETCH_CAP", "0"))
# BM25 + dense RRF in MODE A semantic path (falls back to Chroma-only if BM25 cache missing)
USE_HYBRID_SEMANTIC = os.environ.get("USE_HYBRID_SEMANTIC", "1").lower() in (
    "1",
    "true",
    "yes",
)
# Phase 2: broad retrieve → rerank → adaptive threshold
USE_SEMANTIC_STAGED_RETRIEVAL = os.environ.get("USE_SEMANTIC_STAGED_RETRIEVAL", "1").lower() in (
    "1",
    "true",
    "yes",
)
USE_SEMANTIC_RERANK = os.environ.get("USE_SEMANTIC_RERANK", "1").lower() in (
    "1",
    "true",
    "yes",
)
SEMANTIC_BROAD_FLOOR_DELTA = float(os.environ.get("SEMANTIC_BROAD_FLOOR_DELTA", "0.10"))
SEMANTIC_RERANK_CANDIDATES = int(os.environ.get("SEMANTIC_RERANK_CANDIDATES", "80"))
MIN_SEMANTIC_RERANK_SCORE = float(os.environ.get("MIN_SEMANTIC_RERANK_SCORE", "0.38"))
SEMANTIC_RELATIVE_SCORE_GAP = float(os.environ.get("SEMANTIC_RELATIVE_SCORE_GAP", "0.22"))
# 0 = no soft fallback (prefer zero hits over wrong users)
SEMANTIC_SOFT_FALLBACK = os.environ.get("SEMANTIC_SOFT_FALLBACK", "0").lower() in (
    "1",
    "true",
    "yes",
)
SEMANTIC_SOFT_FALLBACK_MAX = int(os.environ.get("SEMANTIC_SOFT_FALLBACK_MAX", "10"))
# Precision gate: accept without lexical product match if cross-encoder is confident
SEMANTIC_PRODUCT_RERANK_FALLBACK = float(
    os.environ.get("SEMANTIC_PRODUCT_RERANK_FALLBACK", "0.42")
)
# Rerank floor cap for lender+product queries (recall; precision from cohort + rerank)
MIN_SEMANTIC_RERANK_SCORE_LENDER = float(
    os.environ.get("MIN_SEMANTIC_RERANK_SCORE_LENDER", "0.28")
)
# Include users with lender name in message text (not only user_turns.lenders metadata)
SEMANTIC_EXPAND_LENDER_COHORT_FROM_MESSAGES = os.environ.get(
    "SEMANTIC_EXPAND_LENDER_COHORT_FROM_MESSAGES", "1"
).lower() in ("1", "true", "yes")


def semantic_result_limit() -> int | None:
    """None means return every user that passes similarity + fusion rules."""
    return SEMANTIC_TOP_K if SEMANTIC_TOP_K > 0 else None


def semantic_chroma_neighbors_to_fetch(collection_count: int) -> int:
    """How many nearest neighbors to score per sub-query."""
    if collection_count < 1:
        return 0
    if SEMANTIC_CHROMA_FETCH_CAP <= 0:
        return collection_count
    return min(collection_count, SEMANTIC_CHROMA_FETCH_CAP)


def effective_min_similarity_threshold() -> float:
    """Similarity floor for retrieval + fusion (Gemini scores run lower than E5 on Chroma)."""
    if embedding_uses_gemini():
        return GEMINI_MIN_SIMILARITY_THRESHOLD
    return MIN_SIMILARITY_THRESHOLD

# Vector store for pure semantic pipeline: chroma (default) | neo4j (later)
VECTOR_BACKEND = os.environ.get("VECTOR_BACKEND", "chroma").lower()
_neo4j_flag = os.environ.get("USE_NEO4J", "0").lower() in ("1", "true", "yes")
USE_NEO4J = _neo4j_flag and VECTOR_BACKEND == "neo4j"

# Neo4j Aura / self-hosted graph retrieval (inactive while VECTOR_BACKEND=chroma)
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER") or os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

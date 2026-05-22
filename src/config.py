"""Shared configuration for Conversation BI PoC."""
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

# Embeddings: local E5 (default) or Gemini API
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "e5").lower()  # e5 | gemini
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
GEMINI_EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
EMBEDDING_VERSION = os.environ.get(
    "EMBEDDING_VERSION",
    "gemini-embedding-004-v1" if EMBEDDING_BACKEND == "gemini" else "e5-small-v1",
)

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
    global GEMINI_API_KEY, GEMINI_PLANNER_MODEL, USE_LLM_FOR_ANSWER
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=True)
    except ImportError:
        pass
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_PLANNER_MODEL = os.environ.get("GEMINI_PLANNER_MODEL", "gemini-2.0-flash-lite")
    USE_LLM_FOR_ANSWER = os.environ.get("USE_LLM_FOR_ANSWER", "").lower() in (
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

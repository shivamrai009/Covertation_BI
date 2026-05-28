"""Neo4j vector retrieval over :Turn nodes (Gemini embeddings, 768-d cosine)."""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

logger = logging.getLogger(__name__)

TURN_INDEX_NAME = "turn_embeddings"
VECTOR_DIM = int(os.getenv("NEO4J_VECTOR_DIM", "768"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# Hard graph filter on User before vector search (Aura SEARCH syntax).
VECTOR_SEARCH_SEARCH = f"""
MATCH (u:User)
WHERE size($lenders) = 0 OR u.lender IN $lenders
MATCH (u)-[:HAS_TURN]->(turn:Turn)
SEARCH turn IN (
  VECTOR INDEX {TURN_INDEX_NAME}
  FOR $embedding
  LIMIT $top_k
) SCORE AS score
WHERE score >= $threshold
RETURN
    u.user_id AS user_id,
    turn.text AS turn_text,
    turn.turn_id AS chunk_id,
    u.lender AS lender,
    u.credit_score AS credit_score,
    score AS score
ORDER BY score DESC
LIMIT $top_k
"""

VECTOR_SEARCH_LEGACY = """
CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
YIELD node AS t, score
WHERE score >= $threshold
MATCH (u:User)-[:HAS_TURN]->(t)
WHERE size($lenders) = 0 OR u.lender IN $lenders
RETURN
    u.user_id      AS user_id,
    u.lender       AS lender,
    u.credit_score AS credit_score,
    t.turn_id      AS chunk_id,
    t.text         AS turn_text,
    score          AS score
ORDER BY score DESC
LIMIT $top_k
"""

_vector_search_mode_logged = False


def is_neo4j_enabled() -> bool:
    return os.getenv("USE_NEO4J", "0").lower() in ("1", "true", "yes")


def neo4j_config() -> dict[str, str]:
    user = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"
    return {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": user,
        "password": os.getenv("NEO4J_PASSWORD", ""),
        "database": os.getenv("NEO4J_DATABASE", "neo4j"),
    }


def neo4j_session(driver):
    """Open a session on the configured Aura/Neo4j database."""
    return driver.session(database=neo4j_config()["database"])


@lru_cache(maxsize=1)
def get_driver():
    from neo4j import GraphDatabase

    cfg = neo4j_config()
    if not cfg["password"]:
        raise RuntimeError("NEO4J_PASSWORD is not set")
    return GraphDatabase.driver(cfg["uri"], auth=(cfg["user"], cfg["password"]))


def _gemini_api_key() -> str:
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if key.lower() in ("", "your_key_here", "changeme"):
        return ""
    return key


def get_gemini_client():
    """Return (client, backend) where backend is 'genai' or 'legacy'."""
    key = _gemini_api_key()
    if not key:
        return None, "none"
    try:
        from google import genai

        return genai.Client(api_key=key), "genai"
    except ImportError:
        pass
    try:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=key)
        return genai_legacy, "legacy"
    except ImportError:
        logger.warning("No Gemini SDK available for Neo4j embeddings")
        return None, "none"


def _embed_config(task_type: str) -> dict:
    cfg: dict = {"task_type": task_type}
    if "gemini-embedding" in EMBEDDING_MODEL:
        cfg["output_dimensionality"] = VECTOR_DIM
    return cfg


def _embed_genai(client, texts: list[str], task_type: str) -> list[list[float]]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=_embed_config(task_type),
    )
    vectors = [list(e.values) for e in result.embeddings]
    for vec in vectors:
        if len(vec) != VECTOR_DIM:
            raise RuntimeError(
                f"Expected {VECTOR_DIM}-d embeddings from {EMBEDDING_MODEL}, got {len(vec)}"
            )
    return vectors


def _embed_legacy(client, texts: list[str], task_type: str) -> list[list[float]]:
    model = EMBEDDING_MODEL
    if not model.startswith("models/"):
        model = f"models/{model}"
    task = task_type.lower().replace("retrieval_", "retrieval_")
    out: list[list[float]] = []
    for text in texts:
        res = client.embed_content(model=model, content=text, task_type=task)
        emb = res.get("embedding") if isinstance(res, dict) else res["embedding"]
        out.append(list(emb))
    return out


def embed_query(text: str, client=None, backend: str | None = None) -> list[float]:
    q = text.strip()
    if q.startswith("query:"):
        q = q[6:].strip()
    vectors = embed_documents([q], client=client, backend=backend, task_type="RETRIEVAL_QUERY")
    return vectors[0]


def embed_documents(
    texts: list[str],
    client=None,
    backend: str | None = None,
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    if not texts:
        return []
    if client is None or backend is None:
        client, backend = get_gemini_client()
    if not client or backend == "none":
        raise RuntimeError("GEMINI_API_KEY required for Neo4j embeddings")

    if backend == "genai":
        return _embed_genai(client, texts, task_type)
    return _embed_legacy(client, texts, task_type)


def _lenders_param(metadata_filters: Mapping[str, Any] | None) -> list[str]:
    """Neo4j $lenders: empty list = no property filter."""
    if not metadata_filters:
        return []
    lenders: list[str] = []
    primary = (metadata_filters.get("lender") or "").strip()
    if primary:
        lenders.append(primary)
    for raw in metadata_filters.get("lenders") or []:
        s = str(raw).strip()
        if s and s not in lenders:
            lenders.append(s)
    return lenders


def _run_vector_search(
    session,
    *,
    embedding: list[float],
    top_k: int,
    threshold: float,
    lenders: list[str],
):
    global _vector_search_mode_logged
    params = {
        "top_k": top_k,
        "embedding": embedding,
        "threshold": threshold,
        "lenders": lenders,
    }

    for mode, cypher in (
        ("search", VECTOR_SEARCH_SEARCH),
        ("legacy", VECTOR_SEARCH_LEGACY),
    ):
        try:
            if mode == "legacy":
                result = session.run(
                    cypher,
                    index_name=TURN_INDEX_NAME,
                    **params,
                )
            else:
                result = session.run(cypher, **params)
            if not _vector_search_mode_logged:
                logger.info("Neo4j vector search using %s syntax", mode)
                _vector_search_mode_logged = True
            return result
        except Exception as exc:
            logger.debug("Neo4j vector search %s failed: %s", mode, exc)
            continue

    raise RuntimeError("Neo4j vector search failed for SEARCH and legacy syntax")


def search_sub_query(
    sub_query: str,
    threshold: float,
    top_k: int,
    *,
    driver=None,
    gemini_client=None,
    backend: str | None = None,
    metadata_filters: Mapping[str, Any] | None = None,
    lender: str | None = None,
) -> list[dict[str, Any]]:
    """
    Vector search Neo4j Turn index for one sub-query.
    Optional metadata_filters / lender apply a hard User.lender filter before ANN.
    """
    if driver is None:
        driver = get_driver()
    if gemini_client is None or backend is None:
        gemini_client, backend = get_gemini_client()

    filters = dict(metadata_filters or {})
    if lender and not filters.get("lender"):
        filters["lender"] = lender
    lenders = _lenders_param(filters)
    if lenders:
        logger.info("Neo4j hard lender filter: %s", lenders)

    embedding = embed_query(sub_query, gemini_client, backend)
    search_threshold = max(threshold, float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.75")))

    with neo4j_session(driver) as session:
        result = _run_vector_search(
            session,
            embedding=embedding,
            top_k=top_k,
            threshold=search_threshold,
            lenders=lenders,
        )
        hits: list[dict[str, Any]] = []
        for r in result:
            score = float(r["score"])
            if score < search_threshold:
                continue
            hits.append(
                {
                    "user_id": r["user_id"],
                    "turn_text": r["turn_text"],
                    "score": round(score, 4),
                    "chunk_id": r["chunk_id"],
                    "lender": (
                        str(r.get("lender") or "").strip().split(",")[0].strip() or None
                    ),
                    "credit_score": r.get("credit_score"),
                }
            )
        return hits


search_neo4j = search_sub_query


def ping() -> dict[str, Any]:
    driver = get_driver()
    with neo4j_session(driver) as session:
        row = session.run(
            "SHOW INDEXES YIELD name, type WHERE name = $name RETURN name, type",
            name=TURN_INDEX_NAME,
        ).single()
        turn_count = session.run("MATCH (t:Turn) RETURN count(t) AS n").single()["n"]
        user_count = session.run("MATCH (u:User) RETURN count(u) AS n").single()["n"]
    return {
        "ok": True,
        "index": dict(row) if row else None,
        "turn_count": turn_count,
        "user_count": user_count,
    }

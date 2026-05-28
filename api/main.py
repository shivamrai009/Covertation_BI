import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import DebugRequest, EvalSubmitRequest, QueryRequest
from api.serialize import hit_dict, plan_dict, result_dict

app = FastAPI(title="Conversation BI API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    from src.config import (
        EMBEDDING_BACKEND,
        USE_NEO4J,
        USE_PURE_SEMANTIC,
        USE_RETRIEVAL_V2,
        VECTOR_BACKEND,
        chroma_user_turn_collection_name,
        embedding_dimension,
    )

    chroma_info: dict = {}
    if VECTOR_BACKEND == "chroma":
        try:
            from src.semantic_pipeline import get_semantic_chroma_collection

            col, name = get_semantic_chroma_collection()
            chroma_info = {
                "collection": name,
                "count": col.count(),
                "embedding_backend": EMBEDDING_BACKEND,
                "dimensions": embedding_dimension(),
                "expected_collection": chroma_user_turn_collection_name(),
            }
        except Exception as exc:
            chroma_info = {"error": str(exc)}

    return {
        "ok": True,
        "use_pure_semantic": USE_PURE_SEMANTIC,
        "vector_backend": VECTOR_BACKEND,
        "embedding_backend": EMBEDDING_BACKEND,
        "use_neo4j": USE_NEO4J,
        "retrieval_v2": USE_RETRIEVAL_V2,
        "chroma": chroma_info,
    }


@app.post("/query")
def query(req: QueryRequest):
    from src.pipeline import run_query

    r = run_query(req.query, use_planner=req.use_planner, response_mode=req.mode)
    return result_dict(r)


@app.post("/retrieve/debug")
def retrieve_debug(req: DebugRequest):
    from src.config import USE_RETRIEVAL_V2
    from src.query_planner import QueryPlan, plan_query
    from src.retrieval import retrieve as retrieve_v1
    from src.retrieval_v2.debug_trace import retrieve_v2_debug

    try:
        plan = plan_query(req.query) if req.use_planner else QueryPlan.fallback(req.query)
    except Exception:
        plan = QueryPlan.fallback(req.query)

    system = req.system
    if system == "auto":
        system = "v2" if USE_RETRIEVAL_V2 else "v1"

    if system == "v2":
        trace = retrieve_v2_debug(plan)
        trace["system"] = "v2"
        trace["plan"] = plan_dict(plan)
        return trace

    hits = retrieve_v1(plan, top_k=50)
    return {
        "system": "v1",
        "plan": plan_dict(plan),
        "filter_mode": "chunk_sql",
        "bm25": [],
        "dense": [],
        "rrf": [],
        "rerank": [],
        "turns": [],
        "final": [hit_dict(h) for h in hits],
    }


@app.get("/eval/queries")
def eval_queries():
    from src.human_eval.labeling import list_labelable_queries

    return {"query_ids": list_labelable_queries()}


@app.get("/eval/pool")
def eval_pool(query_id: str, annotator: str = ""):
    from src.human_eval.labeling import load_blind_pool, load_judgment

    from src.human_eval.paths import POOL_BLIND_DIR

    if not (POOL_BLIND_DIR / f"{query_id}.yaml").exists():
        raise HTTPException(404, f"No pool for {query_id}. Run eval_export_pools.py")
    pool = load_blind_pool(query_id)
    progress = {}
    if annotator:
        progress = load_judgment(annotator, query_id).get("labels") or {}
    slots = pool.get("candidates") or []
    return {
        "query_id": query_id,
        "query": pool.get("query", ""),
        "candidates": slots,
        "labeled": len(progress),
        "total": len(slots),
        "labels": progress,
    }


@app.post("/eval/submit")
def eval_submit(req: EvalSubmitRequest):
    from src.human_eval.labeling import save_judgment

    path = save_judgment(req.annotator, req.query_id, req.labels, comment=req.comment)
    return {"ok": True, "path": str(path)}


@app.get("/users/{user_id}")
def user_detail(user_id: str):
    from src.db import db_session

    with db_session() as conn:
        chunks = conn.execute(
            "SELECT chunk_id, conversation_id, start_ts, end_ts, chunk_text, topics, lenders, sentiment_proxy "
            "FROM chunks WHERE user_id = ? ORDER BY start_ts DESC LIMIT 20",
            (user_id,),
        ).fetchall()
        messages = conn.execute(
            "SELECT message_id, timestamp, sender, text FROM messages WHERE user_id = ? ORDER BY timestamp DESC LIMIT 50",
            (user_id,),
        ).fetchall()
    return {
        "user_id": user_id,
        "chunks": [dict(r) for r in chunks],
        "messages": [dict(r) for r in messages],
    }

"""Streamlit demo — Gemini planner + evidence-only answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import (
    CHUNK_BOUNDARY_USER_ONLY,
    USE_RETRIEVAL_V2,
    gemini_api_key,
    reload_env,
    SIMILARITY_THRESHOLD,
)
from src.embeddings import embedding_backend
from src.retrieval_v2.embeddings import embedding_backend as retrieval_embedding_backend
from src.retrieval_v2.reranker import reranker_backend
from src.pipeline import run_query

EXAMPLE_QUERIES = [
    "Users asking about home loans last week",
    "Show users frustrated with SBI regarding EMI payments",
    "Find users discussing settlement offers",
    "Users threatening legal escalation",
    "Customers with account closure requests for CapFloat or KVB",
    "How many users asked about credit score improvement?",
]

st.set_page_config(page_title="Conversation BI", layout="wide")
st.title("Conversation BI PoC")
st.caption(
    "Multilingual chunking · cached embeddings · Gemini query planner · evidence-only answers"
)

with st.sidebar:
    st.header("Settings")
    reload_env()
    gemini_ok = bool(gemini_api_key())
    use_planner = st.checkbox("Gemini query planner", value=gemini_ok)
    if not gemini_ok:
        st.warning(
            "GEMINI_API_KEY missing or still `your_key_here` in `.env`. "
            "Save the file, then restart Streamlit."
        )
    st.info(f"Chunk boundary: {'user-only' if CHUNK_BOUNDARY_USER_ONLY else 'all messages'}")
    st.info(f"Similarity threshold: {SIMILARITY_THRESHOLD}")
    backend = embedding_backend()
    if "hashing-fallback" in backend:
        st.error(
            f"Embeddings: {backend}. Results will be much worse than ChatGPT until you "
            "download intfloat/multilingual-e5-small and run: python scripts/build_all.py"
        )
    else:
        st.success(f"Chunk embeddings: {backend}")
    if USE_RETRIEVAL_V2:
        st.success(f"Retrieval: Hybrid V2 ({retrieval_embedding_backend()})")
        st.caption(f"Reranker: {reranker_backend()}")
    else:
        st.info("Retrieval: chunk V1 (set USE_RETRIEVAL_V2=1 for hybrid)")
    st.markdown("**Example queries**")
    for eq in EXAMPLE_QUERIES:
        if st.button(eq, key=eq, use_container_width=True):
            st.session_state["query"] = eq

query = st.text_area(
    "Business query",
    value=st.session_state.get("query", EXAMPLE_QUERIES[0]),
    height=80,
)

if st.button("Search", type="primary") and query:
    with st.spinner("Planning and retrieving..."):
        try:
            result = run_query(query, use_planner=use_planner)
        except Exception as e:
            st.error(str(e))
            st.stop()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Query Plan")
        if getattr(result.plan, "planner_note", ""):
            st.info(result.plan.planner_note)
        st.json(
            {
                "planner": result.plan.planner_backend,
                "semantic_query": result.plan.semantic_query,
                "filters": result.plan.filters,
                "time_range": result.plan.time_range,
                "intent": result.plan.intent,
            }
        )
    with col2:
        st.subheader("SQL filter (SQLite)")
        st.code(getattr(result.plan, "sql_preview", ""), language="sql")
        if result.plan.intent == "count" and result.total_user_count is not None:
            st.metric("Distinct users (SQL count)", result.total_user_count)
            st.caption(f"Sample rows shown: {len(result.chunks)}")
        else:
            st.metric("Users matched", len(result.chunks))

    if result.chunks:
        import pandas as pd

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "user_id": c.user_id,
                        "topics": c.topics,
                        "lenders": c.lenders,
                        "score": round(c.score, 3),
                        "snippet": c.chunk_text[:180].replace("\n", " "),
                    }
                    for c in result.chunks
                ]
            ),
            use_container_width=True,
        )
    else:
        st.warning("No matches.")

    st.subheader("Answer (evidence-only)")
    st.markdown(result.answer)

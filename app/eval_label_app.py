"""Streamlit blind labeling UI — evidence only, no system/scores."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import yaml

from src.human_eval.labeling import (
    list_labelable_queries,
    load_blind_pool,
    load_judgment,
    save_judgment,
)
from src.human_eval.qrels import GRADE_LABELS, RELEVANCE_GRADES

st.set_page_config(page_title="Retrieval Labeling", layout="wide")
st.title("Blind retrieval relevance labeling")
st.caption("You see query + user evidence only. No system IDs, ranks, or scores.")

annotator = st.sidebar.text_input("Annotator ID", value=st.session_state.get("annotator", "annotator_1"))
st.session_state["annotator"] = annotator

queries = list_labelable_queries()
if not queries:
    st.warning("No pools. Run: `python scripts/eval_export_pools.py`")
    st.stop()

qid = st.sidebar.selectbox("Query", queries, index=0)
pool = load_blind_pool(qid)
slots = pool.get("candidates") or []

existing = load_judgment(annotator, qid) if annotator else {}
labels = dict(existing.get("labels") or {})

st.header(pool.get("query_id", qid))
st.subheader(pool.get("query", ""))
st.progress(len(labels) / max(len(slots), 1), text=f"Labeled {len(labels)}/{len(slots)}")

page = st.number_input("Candidate #", min_value=1, max_value=max(1, len(slots)), value=1, step=1)
idx = int(page) - 1
if idx < len(slots):
    slot = slots[idx]
    sid = slot["slot_id"]
    st.markdown(f"**Candidate {idx + 1} / {len(slots)}** — `{sid}`")
    st.text_area("Evidence (user text only)", slot.get("evidence", ""), height=280, disabled=True)

    cols = st.columns(4)
    current = labels.get(sid, {}).get("grade", None)
    for g in RELEVANCE_GRADES:
        if cols[g].button(
            f"{g}: {GRADE_LABELS[g]}",
            key=f"g{g}_{sid}",
            type="primary" if current == g else "secondary",
        ):
            labels[sid] = {"grade": g}
            save_judgment(annotator, qid, labels, comment=existing.get("comment", ""))
            st.rerun()

    comment = st.text_input("Comment (optional)", existing.get("comment", ""))
    if st.button("Save all labels for this query"):
        save_judgment(annotator, qid, labels, comment=comment)
        st.success("Saved")

st.sidebar.markdown("**Grades**")
for g in RELEVANCE_GRADES:
    st.sidebar.write(f"{g} = {GRADE_LABELS[g]}")

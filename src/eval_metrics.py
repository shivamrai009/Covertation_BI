"""Precision / recall / F1 for retrieval vs SQL+user-line ground truth."""
from __future__ import annotations

from dataclasses import dataclass

from src.metadata import chunk_user_matches_filter_topics
from src.plan_types import QueryPlan
from src.plan_utils import normalize_plan
from src.retrieval import RetrievedChunk
from src.retrieval_bridge import retrieve
from src.eval_ir import load_qrels, mrr_at_k, ndcg_at_k, recall_at_k, user_qrel_from_set
from src.retrieval_v2.contamination import contamination_rate
from src.config import PROJECT_ROOT
from src.sql_builder import build_sql_where
from src.db import db_session


@dataclass
class EvalScores:
    query_id: str
    query: str
    k: int
    retrieved: int
    relevant: int
    true_positives: int
    precision: float
    recall: float
    f1: float
    planner: str = ""
    ndcg_at_10: float = 0.0
    mrr_at_10: float = 0.0
    recall_at_50: float = 0.0
    contamination_rate: float = 0.0
    qrel_source: str = "oracle_sql"


def _plan_from_golden(item: dict) -> QueryPlan:
    """Oracle plan: golden YAML defines expected filters (isolates retrieval)."""
    plan = QueryPlan(
        semantic_query=item["query"],
        filters={},
        time_range={},
        top_k=int(item.get("top_k", 20)),
        intent=item.get("intent", "list_users"),
        planner_backend="eval_oracle",
    )
    if item.get("expected_topics"):
        plan.filters["topics"] = list(item["expected_topics"])
    if item.get("expected_lenders"):
        plan.filters["lenders"] = list(item["expected_lenders"])
    if item.get("expected_sentiment"):
        plan.filters["sentiment_proxy"] = item["expected_sentiment"]
    return normalize_plan(plan)


def ground_truth_user_ids(plan: QueryPlan) -> set[str]:
    """
    Oracle ground truth stays chunk-based for comparable P/R/F1 across V1/V2.
    Use eval/qrels/manual_qrels.yaml for non-circular human labels.
    """
    where, params, _ = build_sql_where(plan, table="chunks")
    sql = f"SELECT user_id, chunk_text FROM chunks WHERE {where}"
    filter_topics = (plan.filters or {}).get("topics")

    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()

    relevant: set[str] = set()
    for row in rows:
        if filter_topics and not chunk_user_matches_filter_topics(
            row["chunk_text"], filter_topics
        ):
            continue
        relevant.add(row["user_id"])
    return relevant


def retrieved_user_ids(chunks: list[RetrievedChunk]) -> set[str]:
    return {c.user_id for c in chunks if c.user_id}


def precision_recall_f1(retrieved: set[str], relevant: set[str]) -> tuple[int, float, float, float]:
    if not relevant:
        if not retrieved:
            return 0, 1.0, 1.0, 1.0
        return 0, 0.0, 1.0, 0.0

    tp = len(retrieved & relevant)
    precision = tp / len(retrieved) if retrieved else 0.0
    recall = tp / len(relevant)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return tp, precision, recall, f1


def evaluate_item(item: dict, *, use_planner_fn=None) -> EvalScores:
    """
    use_planner_fn: optional callable(query) -> QueryPlan for end-to-end eval.
    If None, uses oracle filters from golden YAML.
    """
    qid = item["id"]
    query = item["query"]

    if use_planner_fn:
        plan = use_planner_fn(query)
        if plan.intent == "count":
            plan.intent = "list_users"
    else:
        plan = _plan_from_golden(item)

    relevant = ground_truth_user_ids(plan)
    chunks = retrieve(plan, top_k=50)
    retrieved_ordered = [c.user_id for c in chunks if c.user_id]
    retrieved = set(retrieved_ordered)
    tp, p, r, f1 = precision_recall_f1(retrieved, relevant)

    qrels_path = PROJECT_ROOT / "eval" / "qrels" / "manual_qrels.yaml"
    human_qrels = load_qrels(qrels_path)
    if qid in human_qrels:
        qrel = human_qrels[qid]
        qrel_source = "human"
    else:
        qrel = user_qrel_from_set(relevant)
        qrel_source = "oracle_sql"

    user_ranked = retrieved_ordered[:50]
    ndcg = ndcg_at_k(user_ranked, qrel, k=10)
    mrr = mrr_at_k(user_ranked, set(qrel.keys()) & relevant if qrel_source == "human" else relevant, k=10)
    if qrel_source == "human":
        rel_set = {uid for uid, g in qrel.items() if g > 0}
    else:
        rel_set = relevant
    rec50 = recall_at_k(user_ranked, rel_set, k=50)
    contam = contamination_rate(chunks[:10])

    return EvalScores(
        query_id=qid,
        query=query,
        k=len(chunks),
        retrieved=len(retrieved),
        relevant=len(relevant),
        true_positives=tp,
        precision=p,
        recall=r,
        f1=f1,
        planner=getattr(plan, "planner_backend", ""),
        ndcg_at_10=ndcg,
        mrr_at_10=mrr,
        recall_at_50=rec50,
        contamination_rate=contam,
        qrel_source=qrel_source,
    )


def macro_average(scores: list[EvalScores]) -> dict[str, float]:
    if not scores:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "ndcg_at_10": 0.0,
            "mrr_at_10": 0.0,
            "recall_at_50": 0.0,
            "contamination_rate": 0.0,
        }
    n = len(scores)
    return {
        "precision": sum(s.precision for s in scores) / n,
        "recall": sum(s.recall for s in scores) / n,
        "f1": sum(s.f1 for s in scores) / n,
        "ndcg_at_10": sum(s.ndcg_at_10 for s in scores) / n,
        "mrr_at_10": sum(s.mrr_at_10 for s in scores) / n,
        "recall_at_50": sum(s.recall_at_50 for s in scores) / n,
        "contamination_rate": sum(s.contamination_rate for s in scores) / n,
    }

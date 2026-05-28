"""Evaluate MODE A semantic pipeline against golden queries."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import PROJECT_ROOT
from src.eval_metrics import ground_truth_user_ids
from src.plan_types import QueryPlan
from src.semantic_pipeline import run_semantic_pipeline

_TOPIC_TO_PRODUCT: dict[str, str] = {
    "home_loan": "HOME_LOAN",
    "health_insurance": "HEALTH_INSURANCE",
    "emi_payment": "EMI_SUPPORT",
    "settlement": "SETTLEMENT",
    "credit_score": "CREDIT_SCORE",
    "email_drafting": "EMAIL_DRAFTING",
}


@dataclass
class SemanticEvalRow:
    query_id: str
    query: str
    retrieved: int
    relevant: int
    true_positives: int
    precision_at_10: float
    recall_at_50: float
    zero_hit: bool
    route_reason: str = ""
    min_results_ok: bool = True


def _plan_from_golden(item: dict) -> QueryPlan:
    plan = QueryPlan(
        semantic_query=item["query"],
        filters={},
        time_range={},
        intent="list_users",
        planner_backend="eval_oracle",
    )
    if item.get("expected_topics"):
        plan.filters["topics"] = list(item["expected_topics"])
    if item.get("expected_lenders"):
        plan.filters["lenders"] = list(item["expected_lenders"])
    return plan


def ground_truth_semantic_item(item: dict) -> set[str]:
    """
    Oracle aligned with MODE A cohort logic (not chunk-topic gate alone).
    lender+topic benchmarks use lender ∩ (topic tags ∪ product phrases).
    """
    lenders = list(item.get("expected_lenders") or [])
    topics = list(item.get("expected_topics") or [])
    oracle = str(item.get("oracle") or "auto")

    if oracle == "chunk_sql":
        return ground_truth_user_ids(_plan_from_golden(item))

    if oracle in ("lender_product", "auto") and lenders and topics:
        from src.intent.classify_intent import classify_intent
        from src.retrieval_core.cohort import cohort_user_ids_lender_and_product
        from src.semantic_pipeline import allowed_user_ids_for_lenders

        intent = classify_intent(item["query"], {})
        product_id = intent.product or _TOPIC_TO_PRODUCT.get(topics[0])
        if not product_id:
            return ground_truth_user_ids(_plan_from_golden(item))

        meta = {"lenders": lenders, "lender": lenders[0]}
        lender_uids = allowed_user_ids_for_lenders(meta)
        if lender_uids is None:
            return ground_truth_user_ids(_plan_from_golden(item))

        combined, _ = cohort_user_ids_lender_and_product(
            lender_user_ids=lender_uids,
            product_id=product_id,
            topic_keys=topics,
        )
        return combined

    if oracle in ("product_text", "auto") and topics and not lenders:
        from src.intent.classify_intent import classify_intent
        from src.retrieval_core.cohort import (
            allowed_user_ids_for_product,
            allowed_user_ids_for_topics,
        )

        intent = classify_intent(item["query"], {})
        topic_uids = allowed_user_ids_for_topics(topics) or set()
        if intent.product:
            text_uids = allowed_user_ids_for_product(intent.product) or set()
            return topic_uids | text_uids
        return topic_uids

    return ground_truth_user_ids(_plan_from_golden(item))


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    if not retrieved:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for uid in top if uid in relevant)
    return hits / len(top)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 50) -> float:
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len(top & relevant)


def evaluate_semantic_item(item: dict) -> SemanticEvalRow:
    query = item["query"]
    payload = run_semantic_pipeline(query)
    user_ids = [u["user_id"] for u in payload.get("users") or [] if u.get("user_id")]
    relevant = ground_truth_semantic_item(item)
    tp = len(set(user_ids) & relevant)
    min_results = int(item.get("min_results") or 0)
    retrieved_n = len(user_ids)
    min_ok = retrieved_n >= min_results
    return SemanticEvalRow(
        query_id=item.get("id") or query[:24],
        query=query,
        retrieved=retrieved_n,
        relevant=len(relevant),
        true_positives=tp,
        precision_at_10=precision_at_k(user_ids, relevant, 10),
        recall_at_50=recall_at_k(user_ids, relevant, 50),
        zero_hit=bool(payload.get("zero_hit")),
        route_reason=str(payload.get("route_reason") or ""),
        min_results_ok=min_ok,
    )


def load_semantic_benchmark(path: Path | None = None) -> list[dict]:
    path = path or PROJECT_ROOT / "eval" / "semantic_benchmark.yaml"
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return list(data.get("queries") or [])


def macro_semantic_metrics(rows: list[SemanticEvalRow]) -> dict[str, float]:
    if not rows:
        return {}
    n = len(rows)
    return {
        "precision_at_10": sum(r.precision_at_10 for r in rows) / n,
        "recall_at_50": sum(r.recall_at_50 for r in rows) / n,
        "zero_hit_rate": sum(1 for r in rows if r.zero_hit) / n,
        "min_results_pass_rate": sum(1 for r in rows if r.min_results_ok) / n,
    }

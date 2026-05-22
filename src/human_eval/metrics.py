"""IR metrics on human qrels only."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class QueryMetrics:
    query_id: str
    system: str
    ndcg_at_10: float = 0.0
    mrr_at_10: float = 0.0
    map_score: float = 0.0
    recall_at_50: float = 0.0
    precision_at_10: float = 0.0
    contamination_rate: float = 0.0
    evidence_relevance: float = 0.0
    n_retrieved: int = 0
    n_relevant_in_qrels: int = 0
    language: str = ""
    topics: list[str] = field(default_factory=list)
    category: str = ""


def _dcg(rels: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels))


def ndcg_at_k(ranked_ids: list[str], qrel: dict[str, int], k: int = 10) -> float:
    gains = [qrel.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(qrel.values(), reverse=True)[:k]
    ideal_rels = ideal + [0] * max(0, k - len(ideal))
    dcg = _dcg(gains)
    idcg = _dcg(ideal_rels)
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_ids: list[str], qrel: dict[str, int], k: int = 10, *, min_rel: int = 2) -> float:
    for i, uid in enumerate(ranked_ids[:k]):
        if qrel.get(uid, 0) >= min_rel:
            return 1.0 / (i + 1)
    return 0.0


def average_precision(ranked_ids: list[str], qrel: dict[str, int], *, min_rel: int = 2) -> float:
    rel_set = {uid for uid, g in qrel.items() if g >= min_rel}
    if not rel_set:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for i, uid in enumerate(ranked_ids):
        if uid in rel_set:
            hits += 1
            sum_prec += hits / (i + 1)
    return sum_prec / len(rel_set) if rel_set else 0.0


def recall_at_k(ranked_ids: list[str], qrel: dict[str, int], k: int = 50, *, min_rel: int = 2) -> float:
    rel_set = {uid for uid, g in qrel.items() if g >= min_rel}
    if not rel_set:
        return 0.0
    return len(set(ranked_ids[:k]) & rel_set) / len(rel_set)


def precision_at_k(ranked_ids: list[str], qrel: dict[str, int], k: int = 10, *, min_rel: int = 2) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    rel = sum(1 for uid in top if qrel.get(uid, 0) >= min_rel)
    return rel / len(top)


def evidence_relevance_score(ranked_ids: list[str], qrel: dict[str, int], k: int = 10) -> float:
    """Mean graded relevance in top-k (0-3 scale), ignoring unjudged as 0."""
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(qrel.get(uid, 0) for uid in top) / len(top)


def compute_query_metrics(
    query_id: str,
    system: str,
    ranked_user_ids: list[str],
    qrel: dict[str, int],
    *,
    contamination_rate: float = 0.0,
    language: str = "",
    topics: Iterable[str] | None = None,
    category: str = "",
    min_rel: int = 2,
) -> QueryMetrics:
    rel_in_qrels = sum(1 for g in qrel.values() if g >= min_rel)
    return QueryMetrics(
        query_id=query_id,
        system=system,
        ndcg_at_10=ndcg_at_k(ranked_user_ids, qrel, k=10),
        mrr_at_10=mrr_at_k(ranked_user_ids, qrel, k=10, min_rel=min_rel),
        map_score=average_precision(ranked_user_ids, qrel, min_rel=min_rel),
        recall_at_50=recall_at_k(ranked_user_ids, qrel, k=50, min_rel=min_rel),
        precision_at_10=precision_at_k(ranked_user_ids, qrel, k=10, min_rel=min_rel),
        contamination_rate=contamination_rate,
        evidence_relevance=evidence_relevance_score(ranked_user_ids, qrel, k=10),
        n_retrieved=len(ranked_user_ids),
        n_relevant_in_qrels=rel_in_qrels,
        language=language or "unknown",
        topics=list(topics or []),
        category=category or "general",
    )


def macro_metrics(rows: list[QueryMetrics]) -> dict[str, float]:
    if not rows:
        return {}
    n = len(rows)
    keys = (
        "ndcg_at_10",
        "mrr_at_10",
        "map_score",
        "recall_at_50",
        "precision_at_10",
        "contamination_rate",
        "evidence_relevance",
    )
    return {k: sum(getattr(r, k) for r in rows) / n for k in keys}

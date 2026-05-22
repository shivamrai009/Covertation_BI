"""Information retrieval metrics: NDCG, MRR, Recall@K, contamination."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.retrieval_v2.contamination import contamination_rate


@dataclass
class IRMetrics:
    query_id: str
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_50: float
    contamination_rate: float
    retrieved_at_10: int
    relevant: int


def _dcg(rels: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels))


def ndcg_at_k(ranked_ids: list[str], qrel: dict[str, int], k: int = 10) -> float:
    gains = [qrel.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(qrel.values(), reverse=True)[:k]
    ideal_rels = ideal + [0] * (k - len(ideal))
    dcg = _dcg(gains)
    idcg = _dcg(ideal_rels)
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_user_ids: list[str], relevant: set[str], k: int = 10) -> float:
    for i, uid in enumerate(ranked_user_ids[:k]):
        if uid in relevant:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked_user_ids: list[str], relevant: set[str], k: int = 50) -> float:
    if not relevant:
        return 1.0
    top = set(ranked_user_ids[:k])
    return len(top & relevant) / len(relevant)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """
    TREC-style qrels YAML:
    query_id:
      user_id: relevance (0-3)
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {qid: {str(uid): int(rel) for uid, rel in rels.items()} for qid, rels in data.items()}


def user_qrel_from_set(relevant: set[str], grade: int = 2) -> dict[str, int]:
    return {uid: grade for uid in relevant}

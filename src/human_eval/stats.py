"""Statistical comparison V1 vs V2 on per-query metrics."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class ComparisonResult:
    metric: str
    v1_mean: float
    v2_mean: float
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value: float
    significant_005: bool
    wins_v2: int
    losses_v2: int
    ties: int
    n_queries: int


def paired_deltas(
    v1_by_q: dict[str, float],
    v2_by_q: dict[str, float],
) -> list[tuple[str, float]]:
    keys = sorted(set(v1_by_q) & set(v2_by_q))
    return [(k, v2_by_q[k] - v1_by_q[k]) for k in keys]


def bootstrap_ci(
    deltas: list[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    if not deltas:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(n_boot):
        sample = [deltas[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int((alpha / 2) * n_boot)
    hi_idx = int((1 - alpha / 2) * n_boot) - 1
    point = sum(deltas) / n
    return point, means[lo_idx], means[hi_idx]


def wilcoxon_signed_rank(deltas: list[float]) -> float:
    """Approximate two-sided p-value via normal approximation (scipy-free)."""
    n = len(deltas)
    if n < 5:
        return 1.0
    ranks = []
    for i, d in enumerate(sorted((abs(x), x) for x in deltas)):
        pass
    pairs = [(abs(d), d) for d in deltas if d != 0]
    if not pairs:
        return 1.0
    pairs.sort(key=lambda x: x[0])
    w_plus = 0.0
    for rank, (_, d) in enumerate(pairs, start=1):
        if d > 0:
            w_plus += rank
    n_nonzero = len(pairs)
    mean_w = n_nonzero * (n_nonzero + 1) / 4
    var_w = n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) / 24
    if var_w <= 0:
        return 1.0
    z = (w_plus - mean_w) / math.sqrt(var_w)
    # two-sided normal approx
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return min(1.0, max(0.0, p))


def win_loss_tie(v1_by_q: dict[str, float], v2_by_q: dict[str, float], *, eps: float = 1e-6) -> tuple[int, int, int]:
    wins = losses = ties = 0
    for qid in set(v1_by_q) & set(v2_by_q):
        d = v2_by_q[qid] - v1_by_q[qid]
        if d > eps:
            wins += 1
        elif d < -eps:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties


def compare_systems(
    v1_metrics: list[dict],
    v2_metrics: list[dict],
    metric: str = "ndcg_at_10",
    *,
    n_boot: int = 2000,
) -> ComparisonResult:
    v1_by_q = {m["query_id"]: m[metric] for m in v1_metrics}
    v2_by_q = {m["query_id"]: m[metric] for m in v2_metrics}
    paired = paired_deltas(v1_by_q, v2_by_q)
    deltas = [d for _, d in paired]
    delta_mean, ci_low, ci_high = bootstrap_ci(deltas, n_boot=n_boot)
    v1_mean = sum(v1_by_q[q] for q, _ in paired) / len(paired) if paired else 0
    v2_mean = sum(v2_by_q[q] for q, _ in paired) / len(paired) if paired else 0
    p = wilcoxon_signed_rank(deltas)
    wins, losses, ties = win_loss_tie(v1_by_q, v2_by_q)
    return ComparisonResult(
        metric=metric,
        v1_mean=v1_mean,
        v2_mean=v2_mean,
        delta_mean=delta_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p,
        significant_005=p < 0.05,
        wins_v2=wins,
        losses_v2=losses,
        ties=ties,
        n_queries=len(paired),
    )


def compare_all_metrics(
    v1_rows: list[dict],
    v2_rows: list[dict],
    metrics: list[str] | None = None,
) -> list[ComparisonResult]:
    metrics = metrics or [
        "ndcg_at_10",
        "mrr_at_10",
        "map_score",
        "recall_at_50",
        "precision_at_10",
        "evidence_relevance",
        "contamination_rate",
    ]
    return [compare_systems(v1_rows, v2_rows, m) for m in metrics]

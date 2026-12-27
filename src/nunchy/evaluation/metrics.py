"""Information-retrieval evaluation metrics with proper global IDCG."""

from __future__ import annotations

import numpy as np


def precision_at_k(ranked_gif_ids: list[str], ground_truth: dict[str, int], k: int) -> float:
    """Fraction of the top-k ranked items that are relevant."""
    if k <= 0:
        return 0.0
    hits = sum(1 for gid in ranked_gif_ids[:k] if ground_truth.get(gid, 0) > 0)
    return float(hits) / k


def recall_at_k(ranked_gif_ids: list[str], ground_truth: dict[str, int], k: int) -> float:
    """Fraction of all relevant items in ground_truth appearing in the top-k."""
    total_relevant = sum(1 for rel in ground_truth.values() if rel > 0)
    if k <= 0 or total_relevant == 0:
        return 0.0
    hits = sum(1 for gid in ranked_gif_ids[:k] if ground_truth.get(gid, 0) > 0)
    return float(hits) / total_relevant


def ndcg_at_k(ranked_gif_ids: list[str], ground_truth: dict[str, int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k using the global ideal ranking."""
    if k <= 0:
        return 0.0
    gains = [float(ground_truth.get(gid, 0)) for gid in ranked_gif_ids[:k]]
    dcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(gains) if rel > 0)

    ideal_gains = sorted((float(v) for v in ground_truth.values() if v > 0), reverse=True)[:k]
    idcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(ideal_gains))
    return float(dcg / idcg) if idcg > 0 else 0.0


def reciprocal_rank(ranked_gif_ids: list[str], ground_truth: dict[str, int]) -> float:
    """Reciprocal rank of the first relevant item (0.0 if none retrieved)."""
    for rank, gid in enumerate(ranked_gif_ids, start=1):
        if ground_truth.get(gid, 0) > 0:
            return 1.0 / rank
    return 0.0


def average_precision(ranked_gif_ids: list[str], ground_truth: dict[str, int]) -> float:
    """Average precision over all relevant items in ground_truth."""
    total_relevant = sum(1 for rel in ground_truth.values() if rel > 0)
    if total_relevant == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, gid in enumerate(ranked_gif_ids, start=1):
        if ground_truth.get(gid, 0) > 0:
            hits += 1
            precision_sum += hits / rank
    return float(precision_sum / total_relevant)


def compute_query_metrics(
    ranked_gif_ids: list[str],
    ground_truth: dict[str, int],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    """Compute P@k, Recall@k, nDCG@k, MRR, and MAP for a single query ranking."""
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"P@{k}"] = precision_at_k(ranked_gif_ids, ground_truth, k)
        metrics[f"Recall@{k}"] = recall_at_k(ranked_gif_ids, ground_truth, k)
        metrics[f"nDCG@{k}"] = ndcg_at_k(ranked_gif_ids, ground_truth, k)
    metrics["MRR"] = reciprocal_rank(ranked_gif_ids, ground_truth)
    metrics["MAP"] = average_precision(ranked_gif_ids, ground_truth)
    return metrics

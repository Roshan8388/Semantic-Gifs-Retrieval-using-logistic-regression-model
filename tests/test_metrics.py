"""Unit tests for IR evaluation metrics."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.evaluation.metrics import (  # noqa: E402
    average_precision,
    compute_query_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class MetricsTestCase(unittest.TestCase):
    def test_ndcg_uses_global_ideal_ranking(self) -> None:
        # 4 relevant items exist in ground truth, only 1 is retrieved at rank 1.
        gt = {"g1": 1, "g2": 1, "g3": 1, "g4": 1}
        ranked = ["g1", "g9", "g8", "g7", "g6"]
        expected_idcg = sum(1.0 / math.log2(i + 2) for i in range(4))
        expected = 1.0 / expected_idcg
        self.assertAlmostEqual(ndcg_at_k(ranked, gt, k=5), expected, places=6)
        self.assertLess(ndcg_at_k(ranked, gt, k=5), 1.0)

    def test_perfect_ranking_has_ndcg_one(self) -> None:
        gt = {"g1": 1, "g2": 1}
        ranked = ["g2", "g1", "g3", "g4", "g5"]
        self.assertAlmostEqual(ndcg_at_k(ranked, gt, k=5), 1.0, places=6)
        self.assertAlmostEqual(precision_at_k(ranked, gt, k=5), 0.4, places=6)
        self.assertAlmostEqual(recall_at_k(ranked, gt, k=5), 1.0, places=6)
        self.assertAlmostEqual(reciprocal_rank(ranked, gt), 1.0, places=6)
        self.assertAlmostEqual(average_precision(ranked, gt), 1.0, places=6)

    def test_empty_and_zero_cases(self) -> None:
        gt = {"g1": 1}
        ranked = ["g2", "g3", "g4"]
        metrics = compute_query_metrics(ranked, gt, ks=(5,))
        self.assertEqual(metrics["P@5"], 0.0)
        self.assertEqual(metrics["Recall@5"], 0.0)
        self.assertEqual(metrics["nDCG@5"], 0.0)
        self.assertEqual(metrics["MRR"], 0.0)
        self.assertEqual(metrics["MAP"], 0.0)
        self.assertEqual(ndcg_at_k(ranked, {}, k=5), 0.0)
        self.assertEqual(precision_at_k(ranked, gt, k=0), 0.0)


if __name__ == "__main__":
    unittest.main()

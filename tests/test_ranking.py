"""Unit tests for feature engineering, leak prevention, and reranker training."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.data.index import SearchIndex  # noqa: E402
from nunchy.ranking.features import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    build_candidate_feature_matrix,
    feature_vector,
    prepare_training_examples,
    query_weight,
)
from nunchy.ranking.reranker import (  # noqa: E402
    explain_prediction,
    load_reranker,
    rerank_candidates,
    save_reranker,
    train_relevance_model,
)
from nunchy.utils import normalize_gif_id, normalize_query, parse_timestamps  # noqa: E402


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class RankingTestCase(unittest.TestCase):
    def test_feature_metadata_lengths_match(self) -> None:
        self.assertEqual(len(FEATURE_NAMES), 6)
        self.assertEqual(len(FEATURE_DESCRIPTIONS), len(FEATURE_NAMES))

    def test_normalization_helpers(self) -> None:
        self.assertEqual(normalize_gif_id("12.0"), "12")
        self.assertEqual(normalize_gif_id("  GIF_007 "), "gif_007")
        self.assertEqual(normalize_gif_id(float("nan")), "")
        self.assertEqual(normalize_query("  Hello   WORLD "), "hello world")
        parsed = parse_timestamps(
            pd.Series(["2026-10-15T22:40:38", "2026-11-01T04:17:32.931591+00:00"])
        )
        self.assertEqual(int(parsed.isna().sum()), 0)

    def test_query_weight_negation_guard_and_threshold(self) -> None:
        v1 = _unit([1.0, 0.0, 0.0])
        v2 = _unit([0.99, 0.14, 0.0])  # cos ~ 0.990
        self.assertEqual(query_weight("happy cat", v1, "happy cat", v1), 1.0)
        self.assertEqual(query_weight("happy cat", v1, "not happy cat", v2), 0.0)
        self.assertGreater(query_weight("happy cat", v1, "joyful cat", v2), 0.9)
        v_far = _unit([0.5, 0.86, 0.0])
        self.assertEqual(query_weight("happy cat", v1, "angry dog", v_far), 0.0)

    def test_chronological_leak_prevention_and_training(self) -> None:
        gif_vecs = {
            "gif_001": _unit([1.0, 0.0, 0.0]),
            "gif_002": _unit([0.9, 0.1, 0.0]),
            "gif_003": _unit([0.0, 1.0, 0.0]),
            "gif_004": _unit([0.0, 0.9, 0.1]),
        }
        desc_vecs = {
            "gif_001": _unit([1.0, 0.0, 0.0]),
            "gif_002": _unit([0.8, 0.2, 0.0]),
            "gif_003": _unit([0.0, 1.0, 0.0]),
            "gif_004": _unit([0.1, 0.9, 0.0]),
        }
        q_vecs = {
            "happy": _unit([1.0, 0.0, 0.0]),
            "very happy": _unit([0.995, 0.05, 0.0]),
        }
        feedback = pd.DataFrame(
            [
                {
                    "timestamp": "2026-10-01T10:00:00Z",
                    "query": "happy",
                    "gif_id": "gif_001",
                    "similarity": 0.30,
                    "relevance": "relevant",
                },
                {
                    "timestamp": "2026-10-01T10:00:00Z",
                    "query": "happy",
                    "gif_id": "gif_003",
                    "similarity": 0.10,
                    "relevance": "not_relevant",
                },
                {
                    "timestamp": "2026-10-01T10:01:00Z",
                    "query": "very happy",
                    "gif_id": "gif_002",
                    "similarity": 0.28,
                    "relevance": "relevant",
                },
                {
                    "timestamp": "2026-10-01T10:02:00Z",
                    "query": "very happy",
                    "gif_id": "gif_004",
                    "similarity": 0.12,
                    "relevance": "not_relevant",
                },
                {
                    "timestamp": "2026-10-01T10:03:00Z",
                    "query": "very happy",
                    "gif_id": "gif_001",
                    "similarity": 0.29,
                    "relevance": "unsure",
                },
            ]
        )

        examples, counts = prepare_training_examples(
            feedback, gif_vecs, q_vecs, description_vectors=desc_vecs
        )
        self.assertEqual(counts["unsure_rows_excluded"], 1)
        self.assertEqual(counts["usable_examples"], 4)
        # First two rows share timestamp 10:00:00 -> zero prior feedback (no same-batch leakage)
        self.assertEqual(examples.iloc[0]["prior_feedback_count"], 0)
        self.assertEqual(examples.iloc[1]["prior_feedback_count"], 0)
        # Third row at 10:01:00 sees the 2 earlier rows
        self.assertEqual(examples.iloc[2]["prior_feedback_count"], 2)

        trained = train_relevance_model(
            feedback,
            gif_vecs,
            q_vecs,
            description_vectors=desc_vecs,
            prepared_examples=examples,
            prepared_filtering_counts=counts,
        )
        self.assertIsNotNone(trained)
        self.assertEqual(trained["examples"], 4)

        fv = feature_vector(
            {"gif_id": "gif_001", "similarity": 0.30},
            "happy",
            q_vecs["happy"],
            feedback,
            gif_vecs,
            q_vecs,
            description_vectors=desc_vecs,
        )
        self.assertEqual(fv.shape, (6,))
        self.assertGreater(fv[5], 0.9)  # description similarity populated

        cands = [
            {"gif_id": "gif_001", "similarity": 0.30},
            {"gif_id": "gif_003", "similarity": 0.10},
            {"gif_id": "gif_999", "similarity": 0.05},
        ]
        mat = build_candidate_feature_matrix(
            cands, "happy", q_vecs["happy"], feedback, gif_vecs, q_vecs, description_vectors=desc_vecs
        )
        expected_rows = np.vstack(
            [
                feature_vector(
                    c, "happy", q_vecs["happy"], feedback, gif_vecs, q_vecs, description_vectors=desc_vecs
                )
                for c in cands
            ]
        )
        self.assertTrue(np.allclose(mat, expected_rows, atol=1e-7))

        explained = explain_prediction(trained["estimator"], fv)
        self.assertGreater(explained["probability"], 0.5)

        ridge = train_relevance_model(
            feedback,
            gif_vecs,
            q_vecs,
            description_vectors=desc_vecs,
            prepared_examples=examples,
            prepared_filtering_counts=counts,
            model_type="ridge",
        )
        self.assertIsNotNone(ridge)
        ridge_explained = explain_prediction(ridge["estimator"], fv)
        self.assertEqual(ridge_explained["contributions"].shape, (6,))
        self.assertGreater(ridge_explained["probability"], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            artifact = save_reranker(trained, Path(tmp) / "reranker.joblib")
            loaded = load_reranker(artifact)
            self.assertEqual(loaded["examples"], 4)

        index = SearchIndex(
            metadata=pd.DataFrame({"gif_id": ["gif_001", "gif_003"], "filename": ["a.gif", "b.gif"]}),
            frame_metadata=pd.DataFrame({"gif_id": ["gif_001", "gif_003"], "frame_path": ["a.jpg", "b.jpg"]}),
            frame_vectors=np.vstack([gif_vecs["gif_001"], gif_vecs["gif_003"]]),
            frame_vecs_by_gif={"gif_001": gif_vecs["gif_001"][None, :], "gif_003": gif_vecs["gif_003"][None, :]},
            gif_vectors={"gif_001": gif_vecs["gif_001"], "gif_003": gif_vecs["gif_003"]},
            description_vectors={"gif_001": desc_vecs["gif_001"], "gif_003": desc_vecs["gif_003"]},
        )
        reranked = rerank_candidates(
            [
                {"gif_id": "gif_003", "similarity": 0.1, "clip_score": 0.1},
                {"gif_id": "gif_001", "similarity": 0.3, "clip_score": 0.3},
            ],
            "happy",
            q_vecs["happy"],
            feedback,
            index,
            q_vecs,
            trained,
        )
        self.assertEqual(reranked[0]["gif_id"], "gif_001")


if __name__ == "__main__":
    unittest.main()

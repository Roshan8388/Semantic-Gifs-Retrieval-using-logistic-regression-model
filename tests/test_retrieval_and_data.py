"""Unit tests for retrieval scoring, index validation, and data pipeline helpers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.config import CLIP_EMBEDDING_DIM, get_paths, resolve_device  # noqa: E402
from nunchy.data.demo import setup_demo_workspace  # noqa: E402
from nunchy.data.frames import extract_frames  # noqa: E402
from nunchy.data.index import SearchIndex, load_search_index, save_feedback_batch  # noqa: E402
from nunchy.data.ingest import import_gifs  # noqa: E402
from nunchy.data.metadata import build_metadata  # noqa: E402
from nunchy.retrieval.clip_encoder import get_or_encode_queries, load_query_cache, save_query_cache  # noqa: E402
from nunchy.retrieval.scorer import clip_base_score, search_candidates  # noqa: E402


def _make_gif(path: Path, n_frames: int = 3) -> None:
    frames = [Image.new("RGB", (16, 16), color=(i * 60, 40, 80)) for i in range(n_frames)]
    frames[0].save(path, save_all=True, append_images=frames[1:], format="GIF", duration=50, loop=0)


class RetrievalAndDataTestCase(unittest.TestCase):
    def test_clip_base_score_and_modes(self) -> None:
        combined, best, top3 = clip_base_score(np.array([0.1, 0.4, 0.2, 0.3]))
        self.assertAlmostEqual(best, 0.4)
        self.assertAlmostEqual(top3, 0.3)
        self.assertAlmostEqual(combined, 0.65 * 0.4 + 0.35 * 0.3)

        v1 = np.zeros(CLIP_EMBEDDING_DIM, dtype=np.float32)
        v1[0] = 1.0
        v2 = np.zeros(CLIP_EMBEDDING_DIM, dtype=np.float32)
        v2[1] = 1.0
        index = SearchIndex(
            metadata=pd.DataFrame({"gif_id": ["gif_001", "gif_002"], "filename": ["gif_001.gif", "gif_002.gif"]}),
            frame_metadata=pd.DataFrame(
                {"gif_id": ["gif_001", "gif_002"], "frame_path": ["a/frame_000.jpg", "b/frame_001.jpg"]}
            ),
            frame_vectors=np.vstack([v1, v2]),
            frame_vecs_by_gif={"gif_001": v1[None, :], "gif_002": v2[None, :]},
            gif_vectors={"gif_001": v1, "gif_002": v2},
            description_vectors={"gif_001": v1, "gif_002": v2},
        )
        for mode in ("baseline", "hybrid_raw", "hybrid_calibrated"):
            results = search_candidates(v1, index, mode=mode)
            self.assertEqual(results[0]["gif_id"], "gif_001")

    def test_query_cache_avoids_model_load_on_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "query_cache.npz"
            vec = np.ones(CLIP_EMBEDDING_DIM, dtype=np.float32)
            vec /= np.linalg.norm(vec)
            save_query_cache(cache_path, {"hello world": vec})

            loaded = load_query_cache(cache_path)
            self.assertIn("hello world", loaded)

            def _should_not_load():
                raise AssertionError("model_loader should not be called on cache hit")

            result = get_or_encode_queries(
                ["  Hello   World "],
                cache_path=cache_path,
                model_loader=_should_not_load,
            )
            self.assertTrue(np.allclose(result["hello world"], vec))

    def test_pipeline_ingest_extract_metadata_and_index_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = get_paths(Path(tmp))
            paths.incoming_dir.mkdir(parents=True)
            paths.processed_dir.mkdir(parents=True)

            _make_gif(paths.incoming_dir / "a.gif", n_frames=3)
            _make_gif(paths.incoming_dir / "a_dup.gif", n_frames=3)
            (paths.incoming_dir / "not_a_gif.txt").write_text("bad", encoding="utf-8")

            ingest_stats = import_gifs(paths.incoming_dir, paths.raw_dir, verbose=False)
            self.assertEqual(ingest_stats["imported"], 1)
            self.assertEqual(ingest_stats["duplicates"], 1)
            self.assertEqual(ingest_stats["invalid"], 1)

            frame_stats = extract_frames(paths.raw_dir, paths.frames_dir, force=True, verbose=False)
            self.assertEqual(frame_stats["extracted"], 1)
            extracted_jpgs = sorted((paths.frames_dir / "gif_001").glob("*.jpg"))
            self.assertEqual(len(extracted_jpgs), 3)

            pd.DataFrame([{"gif_id": "gif_001", "description": "test reaction"}]).to_csv(
                paths.descriptions_csv, index=False
            )
            meta_df = build_metadata(
                paths.raw_dir,
                paths.frames_dir,
                paths.descriptions_csv,
                paths.gif_metadata_csv,
                root=paths.root,
                verbose=False,
            )
            self.assertEqual(len(meta_df), 1)
            self.assertNotIn("\\", meta_df.loc[0, "frame_paths"])

            # Create synthetic 512-d embeddings matching the 3 frames and verify load_search_index
            pd.DataFrame(
                [
                    {"gif_id": "gif_001", "frame_path": p.relative_to(paths.root).as_posix()}
                    for p in extracted_jpgs
                ]
            ).to_csv(paths.frame_metadata_csv, index=False)
            embs = np.ones((3, CLIP_EMBEDDING_DIM), dtype=np.float32)
            np.save(paths.frame_embeddings_npy, embs)

            loaded = load_search_index(paths)
            self.assertEqual(loaded.frame_vectors.shape, (3, CLIP_EMBEDDING_DIM))
            self.assertIn("gif_001", loaded.gif_vectors)

            # Save feedback batch and verify deduplication
            save_feedback_batch(
                paths.feedback_csv,
                "test query",
                [({"gif_id": "gif_001", "filename": "gif_001.gif", "similarity": 0.25, "final_score": 0.25}, "relevant")],
            )
            updated = save_feedback_batch(
                paths.feedback_csv,
                "Test Query",
                [({"gif_id": "gif_001", "filename": "gif_001.gif", "similarity": 0.25, "final_score": 0.25}, "not_relevant")],
            )
            self.assertEqual(len(updated), 1)
            self.assertEqual(updated.loc[0, "relevance"], "not_relevant")

            # Corrupt embedding dimension should raise ValueError
            np.save(paths.frame_embeddings_npy, np.ones((3, 128), dtype=np.float32))
            with self.assertRaises(ValueError):
                load_search_index(paths)

    def test_resolve_device_and_demo_setup(self) -> None:
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertIn(resolve_device("auto"), {"cpu", "cuda", "mps"})

        with tempfile.TemporaryDirectory() as tmp:
            paths = get_paths(Path(tmp))
            stats = setup_demo_workspace(paths, build_index=False, verbose=False)
            self.assertEqual(stats["imported"], 6)
            self.assertTrue(paths.gif_metadata_csv.is_file())
            self.assertTrue(paths.descriptions_csv.is_file())

            with self.assertRaises(FileExistsError):
                setup_demo_workspace(paths, build_index=False, verbose=False)


if __name__ == "__main__":
    unittest.main()

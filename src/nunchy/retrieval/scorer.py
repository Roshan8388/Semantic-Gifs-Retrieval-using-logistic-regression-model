"""Candidate GIF scoring and ranking using CLIP frame and description embeddings."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from nunchy.config import (
    BASELINE_BEST_WEIGHT,
    BASELINE_TOP3_WEIGHT,
    HYBRID_BEST_WEIGHT,
    HYBRID_DESC_WEIGHT,
    HYBRID_TOP3_WEIGHT,
)

if TYPE_CHECKING:
    from nunchy.data.index import SearchIndex


def clip_base_score(frame_scores: np.ndarray) -> tuple[float, float, float]:
    """Return (combined_score, best_similarity, mean_top3_similarity) for one GIF's frames."""
    if len(frame_scores) == 0:
        return 0.0, 0.0, 0.0
    sorted_scores = np.sort(frame_scores)[::-1]
    best = float(sorted_scores[0])
    top_mean = float(sorted_scores[: min(3, len(sorted_scores))].mean())
    combined = BASELINE_BEST_WEIGHT * best + BASELINE_TOP3_WEIGHT * top_mean
    return combined, best, top_mean


def hybrid_raw_score(frame_scores: np.ndarray, desc_similarity: float) -> float:
    """Uncalibrated raw blend of frame similarity and description cosine similarity."""
    if len(frame_scores) == 0:
        return 0.0
    sorted_scores = np.sort(frame_scores)[::-1]
    best = float(sorted_scores[0])
    top_mean = float(sorted_scores[: min(3, len(sorted_scores))].mean())
    return (
        HYBRID_BEST_WEIGHT * best
        + HYBRID_TOP3_WEIGHT * top_mean
        + HYBRID_DESC_WEIGHT * max(0.0, float(desc_similarity))
    )


def _zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    std = float(np.std(values))
    if std < 1e-8:
        return np.zeros_like(values, dtype=np.float64)
    return (values - float(np.mean(values))) / std


def search_candidates(
    query_vector: np.ndarray,
    index: SearchIndex,
    mode: str = "baseline",
    desc_weight: float = 0.15,
) -> list[dict]:
    """Score and sort all indexed GIFs for a normalized query vector (shape (D,) or (1, D)).

    Supported modes:
        - "baseline": 0.65 * best_frame + 0.35 * top3_mean
        - "hybrid_raw": uncalibrated 0.55 * best + 0.30 * top3 + 0.15 * desc_sim
        - "hybrid_calibrated": z-score normalized frame score + z-score description similarity
    """
    if mode not in {"baseline", "hybrid_raw", "hybrid_calibrated"}:
        raise ValueError(f"Unsupported scoring mode: {mode}")

    q_vec = query_vector[0] if query_vector.ndim == 2 else query_vector
    frame_scores = index.frame_vectors @ q_vec

    scored = index.frame_metadata[["gif_id"]].copy()
    scored["frame_score"] = frame_scores
    if "frame_path" in index.frame_metadata.columns:
        scored["frame_path"] = index.frame_metadata["frame_path"]

    gif_rows = index.metadata.drop_duplicates(subset=["gif_id"], keep="first").set_index(
        "gif_id", drop=False
    )

    candidates = []
    for gif_id, group in scored.groupby("gif_id", sort=False):
        if gif_id not in gif_rows.index:
            continue

        group_scores = group["frame_score"].to_numpy()
        best_idx = group["frame_score"].idxmax()
        best_path = (
            str(group.loc[best_idx, "frame_path"])
            if "frame_path" in group.columns
            else str(best_idx)
        )
        frame_match = re.search(r"frame_(\d+)", best_path)

        base_score, best_sim, _ = clip_base_score(group_scores)
        desc_sim = 0.0
        if index.description_vectors:
            desc_vec = index.description_vectors.get(gif_id)
            if desc_vec is not None:
                desc_sim = max(0.0, float(q_vec @ desc_vec))

        raw_hybrid = hybrid_raw_score(group_scores, desc_sim)
        row = gif_rows.loc[gif_id]
        candidates.append(
            {
                "gif_id": gif_id,
                "filename": row["filename"],
                "similarity": best_sim,
                "mean_frame_similarity": float(group_scores.mean()),
                "best_frame_path": best_path,
                "best_frame_index": int(frame_match.group(1)) if frame_match else int(best_idx),
                "description_similarity": desc_sim,
                "clip_score": base_score,
                "hybrid_raw_score": raw_hybrid,
                "final_score": raw_hybrid if mode == "hybrid_raw" else base_score,
                "description": (
                    str(row["description"])
                    if "description" in index.metadata.columns and pd.notna(row.get("description"))
                    else ""
                ),
                "category": (
                    str(row["category"])
                    if "category" in index.metadata.columns and pd.notna(row.get("category"))
                    else ""
                ),
            }
        )

    if mode == "hybrid_calibrated" and candidates and index.description_vectors:
        base_arr = np.array([c["clip_score"] for c in candidates], dtype=np.float64)
        desc_arr = np.array([c["description_similarity"] for c in candidates], dtype=np.float64)
        blended = (1.0 - desc_weight) * _zscore(base_arr) + desc_weight * _zscore(desc_arr)
        for cand, score in zip(candidates, blended):
            cand["final_score"] = float(score)

    candidates.sort(key=lambda item: item["final_score"], reverse=True)
    return candidates

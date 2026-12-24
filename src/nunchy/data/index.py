"""CLIP index building, validated loading, and relevance feedback persistence."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from nunchy.config import (
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL_NAME,
    DEFAULT_DEVICE,
    ProjectPaths,
    get_paths,
    resolve_device,
)
from nunchy.utils import normalize_gif_id, normalize_query

FEEDBACK_COLUMNS = [
    "timestamp",
    "query",
    "gif_id",
    "filename",
    "similarity",
    "final_score",
    "relevance",
]


@dataclass
class SearchIndex:
    """Validated in-memory representation of Nunchy's GIF and CLIP embeddings."""

    metadata: pd.DataFrame
    frame_metadata: pd.DataFrame
    frame_vectors: np.ndarray
    frame_vecs_by_gif: dict[str, np.ndarray]
    gif_vectors: dict[str, np.ndarray]
    description_vectors: dict[str, np.ndarray]


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def load_search_index(paths: ProjectPaths) -> SearchIndex:
    """Load and validate GIF metadata, frame embeddings, and optional description vectors."""
    required = (paths.gif_metadata_csv, paths.frame_embeddings_npy, paths.frame_metadata_csv)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required file(s) not found:\n" + "\n".join(missing))

    metadata = pd.read_csv(paths.gif_metadata_csv)
    frame_metadata = pd.read_csv(paths.frame_metadata_csv)
    frame_vectors = np.load(paths.frame_embeddings_npy).astype(np.float32)

    if not {"gif_id", "filename"}.issubset(metadata.columns):
        raise ValueError(f"{paths.gif_metadata_csv.name} needs gif_id and filename columns.")
    if not {"gif_id", "frame_path"}.issubset(frame_metadata.columns):
        raise ValueError(f"{paths.frame_metadata_csv.name} needs gif_id and frame_path columns.")
    if frame_vectors.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got {frame_vectors.shape}.")
    if len(frame_metadata) != len(frame_vectors):
        raise ValueError(
            f"Frame CSV has {len(frame_metadata)} rows but embeddings have {len(frame_vectors)}."
        )
    if frame_vectors.shape[1] != CLIP_EMBEDDING_DIM:
        raise ValueError(
            f"Expected {CLIP_EMBEDDING_DIM}-dimensional CLIP embeddings, got {frame_vectors.shape[1]}."
        )

    metadata = metadata.reset_index(drop=True).copy()
    frame_metadata = frame_metadata.reset_index(drop=True).copy()
    metadata["gif_id"] = metadata["gif_id"].map(normalize_gif_id)
    frame_metadata["gif_id"] = frame_metadata["gif_id"].map(normalize_gif_id)

    valid = np.isfinite(frame_vectors).all(axis=1)
    frame_vectors = frame_vectors[valid]
    frame_metadata = frame_metadata.loc[valid].reset_index(drop=True)
    if len(frame_vectors) == 0:
        raise ValueError("No valid frame embeddings found.")

    frame_vectors = _normalize_rows(frame_vectors)

    frame_vecs_by_gif: dict[str, np.ndarray] = {}
    gif_vectors: dict[str, np.ndarray] = {}
    for gif_id, frame_indexes in frame_metadata.groupby("gif_id", sort=False).indices.items():
        vecs = frame_vectors[frame_indexes]
        frame_vecs_by_gif[gif_id] = vecs
        mean_vec = vecs.mean(axis=0)
        gif_vectors[gif_id] = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-12)

    description_vectors: dict[str, np.ndarray] = {}
    if paths.desc_embeddings_npy.exists() and paths.desc_metadata_csv.exists():
        desc_meta = pd.read_csv(paths.desc_metadata_csv)
        desc_vecs = np.load(paths.desc_embeddings_npy).astype(np.float32)
        if (
            desc_vecs.ndim == 2
            and desc_vecs.shape[1] == CLIP_EMBEDDING_DIM
            and len(desc_meta) == len(desc_vecs)
            and "gif_id" in desc_meta.columns
        ):
            desc_meta = desc_meta.reset_index(drop=True).copy()
            desc_meta["gif_id"] = desc_meta["gif_id"].map(normalize_gif_id)
            valid_desc = np.isfinite(desc_vecs).all(axis=1)
            desc_vecs = _normalize_rows(desc_vecs[valid_desc])
            desc_meta = desc_meta.loc[valid_desc].reset_index(drop=True)
            description_vectors = {
                row["gif_id"]: desc_vecs[idx]
                for idx, (_, row) in enumerate(desc_meta.iterrows())
                if row["gif_id"]
            }

    return SearchIndex(
        metadata=metadata,
        frame_metadata=frame_metadata,
        frame_vectors=frame_vectors,
        frame_vecs_by_gif=frame_vecs_by_gif,
        gif_vectors=gif_vectors,
        description_vectors=description_vectors,
    )


def load_feedback(feedback_path: Path) -> pd.DataFrame:
    """Load and normalize saved relevance judgments."""
    if not feedback_path.exists():
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)

    feedback = pd.read_csv(feedback_path)
    required = {"query", "gif_id", "relevance"}
    if not required.issubset(feedback.columns):
        missing = ", ".join(sorted(required - set(feedback.columns)))
        raise ValueError(f"{feedback_path.name} is missing required column(s): {missing}.")

    feedback = feedback.copy()
    feedback["gif_id"] = feedback["gif_id"].map(normalize_gif_id)
    feedback["relevance"] = (
        feedback["relevance"].astype(str).str.strip().str.lower().str.replace(" ", "_")
    )
    return feedback


def save_feedback_batch(
    feedback_path: Path,
    query: str,
    ratings: list[tuple[dict, str]],
) -> pd.DataFrame:
    """Persist submitted judgments, replacing any earlier rating for the same (query, gif_id)."""
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_feedback(feedback_path)
    query_key = normalize_query(query)
    if not existing.empty:
        submitted_ids = {normalize_gif_id(result["gif_id"]) for result, _ in ratings}
        existing = existing[
            ~(
                existing["query"].map(normalize_query).eq(query_key)
                & existing["gif_id"].isin(submitted_ids)
            )
        ]

    timestamp = datetime.now(timezone.utc).isoformat()
    rows = [
        {
            "timestamp": timestamp,
            "query": query.strip(),
            "gif_id": normalize_gif_id(result["gif_id"]),
            "filename": str(result.get("filename", "")),
            "similarity": float(result["similarity"]),
            "final_score": float(result["final_score"]),
            "relevance": label,
        }
        for result, label in ratings
    ]
    updated = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    updated.to_csv(feedback_path, index=False)
    return updated


def encode_frame_paths(
    model,
    preprocess,
    frame_paths: list[Path],
    root: Path,
    device: str = DEFAULT_DEVICE,
    batch_size: int = 8,
    verbose: bool = True,
) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Encode sampled frame images with CLIP and return normalized vectors + metadata rows."""
    import torch

    resolved = resolve_device(device)
    all_embeddings = []
    metadata_rows: list[dict[str, str]] = []

    for start in range(0, len(frame_paths), batch_size):
        batch = frame_paths[start : start + batch_size]
        images = []
        for path in batch:
            with Image.open(path) as img:
                images.append(preprocess(img.convert("RGB")))

        image_batch = torch.stack(images).to(resolved)
        with torch.no_grad():
            features = model.encode_image(image_batch)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        all_embeddings.append(features.cpu().numpy())
        for path in batch:
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                rel = path.as_posix()
            metadata_rows.append({"gif_id": normalize_gif_id(path.parent.name), "frame_path": rel})

        if verbose:
            done = min(start + batch_size, len(frame_paths))
            print(f"  {done}/{len(frame_paths)} frames encoded")

    return np.concatenate(all_embeddings).astype(np.float32), metadata_rows


def build_clip_index(
    paths: ProjectPaths,
    device: str = DEFAULT_DEVICE,
    frame_batch_size: int = 8,
    text_batch_size: int = 32,
    verbose: bool = True,
) -> None:
    """Build CLIP frame embeddings, frame metadata, and optional description embeddings."""
    from nunchy.retrieval.clip_encoder import encode_texts, load_clip_model

    if not paths.frames_dir.exists():
        raise FileNotFoundError(
            f"Frames folder not found: {paths.frames_dir}\nRun nunchy-extract first."
        )

    frame_paths = sorted(paths.frames_dir.glob("*/*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No JPG frames found in {paths.frames_dir}.\nRun nunchy-extract first.")

    resolved = resolve_device(device)
    if verbose:
        gif_count = len({p.parent for p in frame_paths})
        print(f"Found {len(frame_paths)} frames across {gif_count} GIFs.")
        print(f"Loading CLIP {CLIP_MODEL_NAME} ({resolved})...")

    model, preprocess = load_clip_model(CLIP_MODEL_NAME, device=resolved)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("\nEncoding frames...")
    frame_embeddings, frame_rows = encode_frame_paths(
        model,
        preprocess,
        frame_paths,
        root=paths.root,
        device=resolved,
        batch_size=frame_batch_size,
        verbose=verbose,
    )
    np.save(paths.frame_embeddings_npy, frame_embeddings)

    with paths.frame_metadata_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["gif_id", "frame_path"])
        writer.writeheader()
        writer.writerows(frame_rows)

    if verbose:
        print(f"\nFrame embeddings : {frame_embeddings.shape}  ->  {paths.frame_embeddings_npy}")
        print(f"Frame metadata   : {len(frame_rows)} rows  ->  {paths.frame_metadata_csv}")

    if not paths.gif_metadata_csv.exists():
        if verbose:
            print(f"\n{paths.gif_metadata_csv.name} not found -- skipping description embeddings.")
        return

    meta = pd.read_csv(paths.gif_metadata_csv)
    if "description" not in meta.columns:
        if verbose:
            print("\nNo description column in metadata -- skipping description embeddings.")
        return

    meta = meta.copy()
    meta["description"] = meta["description"].fillna("").astype(str).str.strip()
    desc_df = meta[meta["description"] != ""].copy()
    desc_df["gif_id"] = desc_df["gif_id"].map(normalize_gif_id)

    if len(desc_df) == 0:
        if verbose:
            print("\nNo non-empty descriptions found -- skipping description embeddings.")
        return

    if verbose:
        print(f"\nEncoding {len(desc_df)} GIF descriptions...")
    desc_embeddings = encode_texts(
        model,
        desc_df["description"].tolist(),
        device=resolved,
        batch_size=text_batch_size,
    )
    np.save(paths.desc_embeddings_npy, desc_embeddings)
    desc_df[["gif_id"]].to_csv(paths.desc_metadata_csv, index=False)
    if verbose:
        print(f"Description embeddings : {desc_embeddings.shape}  ->  {paths.desc_embeddings_npy}")
        print(f"Description metadata   : {len(desc_df)} rows  ->  {paths.desc_metadata_csv}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build CLIP frame and description embeddings.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    args = parser.parse_args(argv)
    build_clip_index(get_paths(args.root), device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

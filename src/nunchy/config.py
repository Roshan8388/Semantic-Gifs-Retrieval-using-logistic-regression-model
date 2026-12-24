"""Paths, model settings, and scoring weights for Nunchy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CLIP_MODEL_NAME = "ViT-B/32"
CLIP_EMBEDDING_DIM = 512
DEFAULT_DEVICE = "auto"

BASELINE_BEST_WEIGHT = 0.65
BASELINE_TOP3_WEIGHT = 0.35

HYBRID_BEST_WEIGHT = 0.55
HYBRID_TOP3_WEIGHT = 0.30
HYBRID_DESC_WEIGHT = 0.15


def resolve_device(device: str | None = None) -> str:
    """Resolve 'auto' or None to cuda/mps/cpu depending on available hardware."""
    requested = (device or DEFAULT_DEVICE).strip().lower()
    if requested != "auto":
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward from start to find requirements.txt or .git."""
    origin = (start or Path(__file__).resolve()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "requirements.txt").is_file() or (candidate / ".git").exists():
            return candidate
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem layout for datasets, embeddings, and evaluation outputs."""

    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def incoming_dir(self) -> Path:
        return self.data_dir / "incoming"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def frames_dir(self) -> Path:
        return self.processed_dir / "frames"

    @property
    def descriptions_csv(self) -> Path:
        return self.processed_dir / "descriptions.csv"

    @property
    def gif_metadata_csv(self) -> Path:
        return self.processed_dir / "metadata_with_descriptions.csv"

    @property
    def frame_metadata_csv(self) -> Path:
        return self.processed_dir / "clip_frame_metadata.csv"

    @property
    def frame_embeddings_npy(self) -> Path:
        return self.processed_dir / "clip_frame_embeddings.npy"

    @property
    def desc_metadata_csv(self) -> Path:
        return self.processed_dir / "description_metadata.csv"

    @property
    def desc_embeddings_npy(self) -> Path:
        return self.processed_dir / "description_embeddings.npy"

    @property
    def feedback_csv(self) -> Path:
        return self.processed_dir / "relevance_feedback.csv"

    @property
    def query_cache_npz(self) -> Path:
        return self.processed_dir / "query_embeddings_cache.npz"

    @property
    def models_dir(self) -> Path:
        return self.processed_dir / "models"

    @property
    def reranker_artifact(self) -> Path:
        return self.models_dir / "reranker.joblib"

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "evaluation"


def get_paths(root: Path | str | None = None) -> ProjectPaths:
    """Return ProjectPaths anchored at root or the detected repository root."""
    resolved = Path(root).resolve() if root is not None else find_project_root()
    return ProjectPaths(root=resolved)

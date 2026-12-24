"""Nunchy: CLIP-based semantic GIF retrieval with learned relevance reranking."""

from nunchy.config import CLIP_MODEL_NAME, DEFAULT_DEVICE, ProjectPaths, get_paths

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CLIP_MODEL_NAME",
    "DEFAULT_DEVICE",
    "ProjectPaths",
    "get_paths",
]

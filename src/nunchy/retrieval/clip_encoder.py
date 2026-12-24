"""CLIP model loading, background warmup, and cached text encoding."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from nunchy.config import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, DEFAULT_DEVICE, resolve_device
from nunchy.utils import normalize_query

_WARMUP_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nunchy-clip")


def load_clip_model(model_name: str = CLIP_MODEL_NAME, device: str = DEFAULT_DEVICE):
    """Load an OpenAI CLIP model in eval mode."""
    import clip

    resolved = resolve_device(device)
    model, preprocess = clip.load(model_name, device=resolved)
    model.eval()
    return model, preprocess


def start_clip_warmup(
    model_name: str = CLIP_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
) -> Future:
    """Begin loading CLIP on a background thread so UIs can render immediately."""
    return _WARMUP_EXECUTOR.submit(load_clip_model, model_name, device)


def encode_texts(
    model,
    texts: list[str],
    device: str = DEFAULT_DEVICE,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode a list of texts into L2-normalized float32 CLIP vectors."""
    import clip
    import torch

    if not texts:
        return np.empty((0, CLIP_EMBEDDING_DIM), dtype=np.float32)

    resolved = resolve_device(device)
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(resolved)
        with torch.no_grad():
            features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        batches.append(features.cpu().numpy().astype(np.float32))
    return np.concatenate(batches, axis=0)


def encode_text(model, text: str, device: str = DEFAULT_DEVICE) -> np.ndarray:
    """Encode a single text string into shape (1, 512) float32 vector."""
    return encode_texts(model, [text], device=device)


def load_query_cache(
    cache_path: Path,
    model_name: str = CLIP_MODEL_NAME,
) -> dict[str, np.ndarray]:
    """Load cached normalized_query -> 512-d CLIP vector entries from disk."""
    if not cache_path.is_file():
        return {}
    try:
        with np.load(cache_path, allow_pickle=False) as payload:
            cached_model = str(payload["model_name"].item()) if "model_name" in payload else ""
            if cached_model != model_name:
                return {}
            keys = payload["keys"].tolist()
            vectors = payload["vectors"].astype(np.float32)
            if len(keys) != len(vectors):
                return {}
            return {str(k): vectors[i] for i, k in enumerate(keys)}
    except Exception:
        return {}


def save_query_cache(
    cache_path: Path,
    cache: dict[str, np.ndarray],
    model_name: str = CLIP_MODEL_NAME,
) -> None:
    """Persist query embedding cache to disk (best-effort)."""
    if not cache:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.asarray(list(cache.keys()), dtype=str)
        vectors = np.vstack([cache[k] for k in keys]).astype(np.float32)
        tmp_path = cache_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            model_name=np.asarray(model_name),
            keys=keys,
            vectors=vectors,
        )
        tmp_path.replace(cache_path)
    except OSError:
        return


def get_or_encode_queries(
    texts: list[str],
    cache_path: Path | None = None,
    in_memory_cache: dict[str, np.ndarray] | None = None,
    model=None,
    model_loader: Callable[[], object] | None = None,
    model_name: str = CLIP_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
) -> dict[str, np.ndarray]:
    """Return normalized_query -> vector, loading CLIP only when cache misses occur."""
    cache = in_memory_cache if in_memory_cache is not None else {}
    if not cache and cache_path is not None:
        cache.update(load_query_cache(cache_path, model_name=model_name))

    missing: dict[str, str] = {}
    for text in texts:
        key = normalize_query(text)
        if key and key not in cache:
            missing.setdefault(key, text)

    if missing:
        active_model = model
        if active_model is None:
            if model_loader is not None:
                active_model = model_loader()
            else:
                active_model, _ = load_clip_model(model_name=model_name, device=device)

        missing_keys = list(missing.keys())
        vectors = encode_texts(active_model, [missing[k] for k in missing_keys], device=device)
        cache.update(zip(missing_keys, vectors))
        if cache_path is not None:
            save_query_cache(cache_path, cache, model_name=model_name)

    return cache

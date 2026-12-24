"""CLIP encoding and candidate scoring."""

from nunchy.retrieval.clip_encoder import (
    encode_text,
    encode_texts,
    get_or_encode_queries,
    load_clip_model,
    load_query_cache,
    save_query_cache,
    start_clip_warmup,
)
from nunchy.retrieval.scorer import (
    clip_base_score,
    hybrid_raw_score,
    search_candidates,
)

__all__ = [
    "clip_base_score",
    "encode_text",
    "encode_texts",
    "get_or_encode_queries",
    "hybrid_raw_score",
    "load_clip_model",
    "load_query_cache",
    "save_query_cache",
    "search_candidates",
    "start_clip_warmup",
]

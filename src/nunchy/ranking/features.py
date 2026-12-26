"""Feature construction and leak-free chronological training dataset builder."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from nunchy.utils import normalize_gif_id, normalize_query, parse_timestamps

FEATURE_NAMES = (
    "CLIP best-frame similarity",
    "Similarity to relevant GIFs",
    "Similarity to not-relevant GIFs",
    "Prior relevant rating for this GIF",
    "Prior not-relevant rating for this GIF",
    "Description-query text similarity",
)

FEATURE_DESCRIPTIONS = (
    "Best frame/query CLIP cosine similarity",
    "Visual affinity to other GIFs rated relevant for this or a similar search",
    "Visual affinity to other GIFs rated not relevant for this or a similar search",
    "Strength of an earlier relevant label for this exact GIF",
    "Strength of an earlier not-relevant label for this exact GIF",
    "CLIP text-to-text cosine similarity between query and GIF description",
)

QUERY_SIMILARITY_THRESHOLD = 0.90
QUERY_SIMILARITY_FULL_WEIGHT = 0.98
MINIMUM_TRAINING_EXAMPLES = 4
NEGATION_TOKENS = frozenset({"not", "no", "never", "without"})


def query_weight(
    query_key: str,
    query_vector: np.ndarray,
    saved_query_key: str,
    saved_query_vector: np.ndarray | None,
) -> float:
    """Compute cross-query feedback transfer weight with a negation polarity guard."""
    if query_key == saved_query_key:
        return 1.0
    if saved_query_vector is None:
        return 0.0

    query_tokens = set(re.findall(r"\b[\w']+\b", query_key))
    saved_query_tokens = set(re.findall(r"\b[\w']+\b", saved_query_key))
    if bool(query_tokens & NEGATION_TOKENS) != bool(saved_query_tokens & NEGATION_TOKENS):
        return 0.0

    similarity = float(query_vector @ saved_query_vector)
    return float(
        np.clip(
            (similarity - QUERY_SIMILARITY_THRESHOLD)
            / (QUERY_SIMILARITY_FULL_WEIGHT - QUERY_SIMILARITY_THRESHOLD),
            0.0,
            1.0,
        )
    )


def _build_features_from_history(
    candidate_id: str,
    candidate_similarity: float,
    query_key: str,
    query_vector: np.ndarray,
    history_records: list[tuple[str, str, str]],
    gif_vectors: dict[str, np.ndarray],
    query_vectors: dict[str, np.ndarray],
    query_weights: dict[str, float] | None = None,
    description_vectors: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Fast core feature computation over pre-normalized (query_key, gif_id, label) records."""
    candidate_vector = gif_vectors.get(candidate_id)

    positive_examples: list[tuple[float, float]] = []
    negative_examples: list[tuple[float, float]] = []
    same_gif_positive: list[float] = []
    same_gif_negative: list[float] = []

    for saved_query_key, rated_gif_id, label in history_records:
        if label not in {"relevant", "not_relevant"}:
            continue

        weight = (
            query_weights.get(saved_query_key, 0.0)
            if query_weights is not None
            else query_weight(
                query_key,
                query_vector,
                saved_query_key,
                query_vectors.get(saved_query_key),
            )
        )
        if weight <= 0:
            continue

        if rated_gif_id == candidate_id:
            (same_gif_positive if label == "relevant" else same_gif_negative).append(weight)
            continue

        rated_vector = gif_vectors.get(rated_gif_id)
        if candidate_vector is None or rated_vector is None:
            continue
        affinity = max(0.0, float(candidate_vector @ rated_vector))
        (positive_examples if label == "relevant" else negative_examples).append((affinity, weight))

    def weighted_affinity(examples: list[tuple[float, float]]) -> float:
        if not examples:
            return 0.0
        similarities, weights = zip(*examples)
        return float(np.average(similarities, weights=weights))

    desc_sim = 0.0
    if description_vectors is not None:
        desc_vec = description_vectors.get(candidate_id)
        if desc_vec is not None:
            desc_sim = max(0.0, float(query_vector @ desc_vec))

    return np.asarray(
        [
            candidate_similarity,
            weighted_affinity(positive_examples),
            weighted_affinity(negative_examples),
            max(same_gif_positive, default=0.0),
            max(same_gif_negative, default=0.0),
            desc_sim,
        ],
        dtype=np.float64,
    )


def feature_vector(
    candidate: dict,
    query: str,
    query_vector: np.ndarray,
    feedback_history: pd.DataFrame,
    gif_vectors: dict[str, np.ndarray],
    query_vectors: dict[str, np.ndarray],
    query_weights: dict[str, float] | None = None,
    description_vectors: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Build the 6-element feature vector for a (query, candidate GIF) pair."""
    records = [
        (normalize_query(row.query), normalize_gif_id(row.gif_id), str(row.relevance))
        for row in feedback_history.itertuples(index=False)
    ]
    return _build_features_from_history(
        candidate_id=normalize_gif_id(candidate["gif_id"]),
        candidate_similarity=float(candidate.get("similarity", 0.0)),
        query_key=normalize_query(query),
        query_vector=query_vector,
        history_records=records,
        gif_vectors=gif_vectors,
        query_vectors=query_vectors,
        query_weights=query_weights,
        description_vectors=description_vectors,
    )


def build_candidate_feature_matrix(
    candidates: list[dict],
    query: str,
    query_vector: np.ndarray,
    feedback_history: pd.DataFrame,
    gif_vectors: dict[str, np.ndarray],
    query_vectors: dict[str, np.ndarray],
    query_weights: dict[str, float] | None = None,
    description_vectors: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Vectorized 6-feature matrix (N_candidates x 6) matching feature_vector."""
    n = len(candidates)
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    q_vec = query_vector[0] if query_vector.ndim == 2 else query_vector
    query_key = normalize_query(query)
    cand_ids = [normalize_gif_id(c["gif_id"]) for c in candidates]
    features = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    features[:, 0] = [float(c.get("similarity", 0.0)) for c in candidates]

    if description_vectors:
        for i, cid in enumerate(cand_ids):
            desc_vec = description_vectors.get(cid)
            if desc_vec is not None:
                features[i, 5] = max(0.0, float(q_vec @ desc_vec))

    pos_rows: list[tuple[str, float]] = []
    neg_rows: list[tuple[str, float]] = []
    same_pos: dict[str, float] = {}
    same_neg: dict[str, float] = {}

    for row in feedback_history.itertuples(index=False):
        label = str(row.relevance)
        if label not in {"relevant", "not_relevant"}:
            continue
        saved_q = normalize_query(row.query)
        weight = (
            query_weights.get(saved_q, 0.0)
            if query_weights is not None
            else query_weight(query_key, q_vec, saved_q, query_vectors.get(saved_q))
        )
        if weight <= 0:
            continue
        rated_id = normalize_gif_id(row.gif_id)
        if label == "relevant":
            same_pos[rated_id] = max(same_pos.get(rated_id, 0.0), weight)
            if rated_id in gif_vectors:
                pos_rows.append((rated_id, weight))
        else:
            same_neg[rated_id] = max(same_neg.get(rated_id, 0.0), weight)
            if rated_id in gif_vectors:
                neg_rows.append((rated_id, weight))

    for i, cid in enumerate(cand_ids):
        features[i, 3] = same_pos.get(cid, 0.0)
        features[i, 4] = same_neg.get(cid, 0.0)

    valid_idx = [i for i, cid in enumerate(cand_ids) if cid in gif_vectors]
    if valid_idx and (pos_rows or neg_rows):
        cand_mat = np.vstack([gif_vectors[cand_ids[i]] for i in valid_idx]).astype(np.float64)
        valid_ids = np.array([cand_ids[i] for i in valid_idx], dtype=object)

        for col_idx, rows in ((1, pos_rows), (2, neg_rows)):
            if not rows:
                continue
            rated_ids = np.array([gid for gid, _ in rows], dtype=object)
            weights = np.array([w for _, w in rows], dtype=np.float64)
            rated_mat = np.vstack([gif_vectors[gid] for gid, _ in rows]).astype(np.float64)
            sim_mat = np.maximum(0.0, cand_mat @ rated_mat.T)
            mask = valid_ids[:, None] != rated_ids[None, :]
            w_mat = mask * weights[None, :]
            denom = w_mat.sum(axis=1)
            avg = np.where(denom > 0, (sim_mat * w_mat).sum(axis=1) / np.maximum(denom, 1e-12), 0.0)
            features[valid_idx, col_idx] = avg

    return features


def prepare_training_examples(
    feedback: pd.DataFrame,
    gif_vectors: dict[str, np.ndarray],
    query_vectors: dict[str, np.ndarray],
    description_vectors: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return chronological, leak-free training examples and filtering diagnostics."""
    total_rows = len(feedback)
    relevance = feedback["relevance"].astype(str).str.strip().str.lower().str.replace(" ", "_")
    unsure_rows = int(relevance.eq("unsure").sum())
    labeled_mask = relevance.isin({"relevant", "not_relevant"})
    other_label_rows = int((~labeled_mask & ~relevance.eq("unsure")).sum())

    labels = feedback.loc[labeled_mask].copy()
    labels["gif_id"] = labels["gif_id"].map(normalize_gif_id)
    labels["relevance"] = relevance.loc[labeled_mask]
    labels["_row_order"] = np.arange(total_rows)[labeled_mask.to_numpy()]

    if "similarity" in labels.columns:
        labels["similarity"] = pd.to_numeric(labels["similarity"], errors="coerce")
    else:
        labels["similarity"] = np.nan
    missing_score_rows = int(labels["similarity"].isna().sum())
    labels = labels.dropna(subset=["similarity"]).copy()

    if "timestamp" not in labels.columns:
        labels["timestamp"] = None
    labels["_timestamp"] = parse_timestamps(labels["timestamp"])
    labels["query_key"] = labels["query"].map(normalize_query)
    labels = labels.sort_values(["_timestamp", "_row_order"], kind="stable", na_position="first")

    before_dedup = len(labels)
    labels = labels.drop_duplicates(subset=["query_key", "gif_id"], keep="last").copy()
    duplicate_rows_reduced = before_dedup - len(labels)
    labels = labels.sort_values(["_timestamp", "_row_order"], kind="stable", na_position="first")

    saved_query_keys = labels["query_key"].unique()
    query_weights_by_query: dict[str, dict[str, float]] = {}
    for query_key in saved_query_keys:
        q_vec = query_vectors.get(query_key)
        if q_vec is None:
            continue
        query_weights_by_query[query_key] = {
            saved_key: query_weight(query_key, q_vec, saved_key, query_vectors.get(saved_key))
            for saved_key in saved_query_keys
        }

    sorted_records = [
        (row.query_key, row.gif_id, row.relevance)
        for row in labels.itertuples(index=False)
    ]
    timestamps = labels["_timestamp"].tolist()
    nat_offset = sum(1 for ts in timestamps if pd.isna(ts))

    examples = []
    missing_vector_rows = 0
    hist_end = nat_offset
    for idx, row in enumerate(labels.itertuples(index=False)):
        if row.gif_id not in gif_vectors:
            missing_vector_rows += 1
            continue
        q_vec = query_vectors.get(row.query_key)
        if q_vec is None:
            missing_vector_rows += 1
            continue

        row_ts = timestamps[idx]
        if pd.isna(row_ts):
            history_slice: list[tuple[str, str, str]] = []
        else:
            while hist_end < idx and timestamps[hist_end] < row_ts:
                hist_end += 1
            history_slice = sorted_records[nat_offset:hist_end]

        examples.append(
            {
                "timestamp": row.timestamp,
                "query": row.query,
                "gif_id": row.gif_id,
                "relevance": row.relevance,
                "target": 1 if row.relevance == "relevant" else 0,
                "similarity": row.similarity,
                "prior_feedback_count": len(history_slice),
                "features": _build_features_from_history(
                    candidate_id=row.gif_id,
                    candidate_similarity=float(row.similarity),
                    query_key=row.query_key,
                    query_vector=q_vec,
                    history_records=history_slice,
                    gif_vectors=gif_vectors,
                    query_vectors=query_vectors,
                    query_weights=query_weights_by_query[row.query_key],
                    description_vectors=description_vectors,
                ),
            }
        )

    example_frame = pd.DataFrame(
        examples,
        columns=[
            "timestamp",
            "query",
            "gif_id",
            "relevance",
            "target",
            "similarity",
            "prior_feedback_count",
            "features",
        ],
    )
    counts = {
        "total_rows": total_rows,
        "unsure_rows_excluded": unsure_rows,
        "other_label_rows_excluded": other_label_rows,
        "duplicate_rows_reduced": duplicate_rows_reduced,
        "missing_score_rows": missing_score_rows,
        "missing_vector_rows": missing_vector_rows,
        "usable_examples": len(example_frame),
    }
    return example_frame, counts

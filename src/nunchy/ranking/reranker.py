"""Training, persistence, inference, and explainability for the learned reranker."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nunchy.data.index import SearchIndex
from nunchy.ranking.features import (
    FEATURE_NAMES,
    MINIMUM_TRAINING_EXAMPLES,
    build_candidate_feature_matrix,
    prepare_training_examples,
    query_weight,
)
from nunchy.utils import normalize_query


def train_relevance_model(
    feedback: pd.DataFrame,
    gif_vectors: dict[str, np.ndarray],
    query_vectors: dict[str, np.ndarray],
    description_vectors: dict[str, np.ndarray] | None = None,
    prepared_examples: pd.DataFrame | None = None,
    prepared_filtering_counts: dict[str, int] | None = None,
    C: float = 1.0,
    model_type: str = "logistic_regression",
) -> dict | None:
    """Train a standardized binary reranker on chronologically valid feedback."""
    if prepared_examples is None:
        examples, filtering_counts = prepare_training_examples(
            feedback,
            gif_vectors,
            query_vectors,
            description_vectors=description_vectors,
        )
    else:
        examples = prepared_examples
        filtering_counts = prepared_filtering_counts or {}

    if len(examples) < MINIMUM_TRAINING_EXAMPLES or examples["target"].nunique() < 2:
        return None

    features = np.vstack(examples["features"].to_numpy())
    targets = examples["target"].to_numpy(dtype=np.int64)

    if model_type == "logistic_regression":
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
    elif model_type == "ridge":
        clf = RidgeClassifier(alpha=1.0 / max(C, 1e-6), random_state=42)
    else:
        raise ValueError(f"Unsupported reranker model_type: {model_type}")

    estimator = Pipeline([("scale", StandardScaler()), ("logistic_regression", clf)])
    estimator.fit(features, targets)

    return {
        "estimator": estimator,
        "model_type": model_type,
        "examples": len(targets),
        "relevant": int(targets.sum()),
        "not_relevant": int(len(targets) - targets.sum()),
        "feature_names": FEATURE_NAMES,
        "training_examples": examples,
        "filtering_counts": filtering_counts,
    }


def explain_prediction(estimator: Pipeline, features: np.ndarray) -> dict:
    """Compute standardized inputs, feature contributions, logit, and relevance probability."""
    scaler = estimator.named_steps["scale"]
    classifier = estimator.named_steps["logistic_regression"]

    feat_2d = features.reshape(1, -1)
    standardized = scaler.transform(feat_2d)[0]
    coef = np.ravel(classifier.coef_)
    contributions = coef * standardized
    intercept = float(np.ravel(classifier.intercept_)[0])
    logit = float(intercept + contributions.sum())

    if hasattr(estimator, "predict_proba"):
        probability = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40))))
        model_probability = float(estimator.predict_proba(feat_2d)[0, 1])
        if not np.isclose(probability, model_probability, rtol=1e-6, atol=1e-7):
            raise ValueError("Displayed relevance calculation did not match predict_proba output.")
    else:
        probability = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40))))

    return {
        "features": features,
        "standardized": standardized,
        "contributions": contributions,
        "intercept": intercept,
        "logit": logit,
        "probability": probability,
    }


def rerank_candidates(
    candidates: list[dict],
    query: str,
    query_vector: np.ndarray,
    feedback: pd.DataFrame,
    index: SearchIndex,
    query_vectors: dict[str, np.ndarray],
    trained_model: dict | None,
) -> list[dict]:
    """Score and sort candidates using trained_model, or fall back to CLIP order."""
    if trained_model is None:
        return sorted(candidates, key=lambda item: item["clip_score"], reverse=True)

    q_vec = query_vector[0] if query_vector.ndim == 2 else query_vector
    query_key = normalize_query(query)
    labeled = feedback[feedback["relevance"].isin(["relevant", "not_relevant"])]
    query_weights = {
        saved_key: query_weight(query_key, q_vec, saved_key, query_vectors.get(saved_key))
        for saved_key in labeled["query"].map(normalize_query).unique()
    }

    estimator = trained_model["estimator"]
    feature_matrix = build_candidate_feature_matrix(
        candidates,
        query,
        q_vec,
        feedback,
        index.gif_vectors,
        query_vectors,
        query_weights=query_weights,
        description_vectors=index.description_vectors,
    )
    reranked = []
    for candidate, fv in zip(candidates, feature_matrix):
        explained = explain_prediction(estimator, fv)
        ranked = candidate.copy()
        ranked["relevance_probability"] = explained["probability"]
        ranked["final_score"] = explained["probability"]
        ranked["prediction_features"] = explained["features"]
        ranked["prediction_standardized"] = explained["standardized"]
        ranked["prediction_contributions"] = explained["contributions"]
        ranked["prediction_logit"] = explained["logit"]
        ranked["prediction_intercept"] = explained["intercept"]
        reranked.append(ranked)

    reranked.sort(key=lambda item: item["relevance_probability"], reverse=True)
    return reranked


def save_reranker(trained_model: dict, path: Path) -> Path:
    """Serialize the trained reranker artifact to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "estimator": trained_model["estimator"],
        "model_type": trained_model.get("model_type", "logistic_regression"),
        "examples": trained_model["examples"],
        "relevant": trained_model["relevant"],
        "not_relevant": trained_model["not_relevant"],
        "feature_names": trained_model["feature_names"],
    }
    joblib.dump(payload, path)
    return path


def load_reranker(path: Path) -> dict:
    """Load a previously serialized reranker artifact."""
    return joblib.load(path)

"""Leave-one-query-out (LQOO) retrieval benchmark for Nunchy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nunchy.config import DEFAULT_DEVICE, ProjectPaths, get_paths, resolve_device
from nunchy.data.index import SearchIndex, load_feedback, load_search_index
from nunchy.evaluation.metrics import compute_query_metrics
from nunchy.ranking.features import (
    FEATURE_NAMES,
    build_candidate_feature_matrix,
    prepare_training_examples,
    query_weight,
)
from nunchy.ranking.reranker import explain_prediction, save_reranker, train_relevance_model
from nunchy.retrieval.clip_encoder import get_or_encode_queries, load_clip_model
from nunchy.retrieval.scorer import search_candidates
from nunchy.utils import normalize_query, parse_timestamps

MIN_RELEVANT = 1
MIN_NOT_RELEVANT = 1


def _score_with_reranker(
    query_text: str,
    query_vec: np.ndarray,
    all_gif_ids: list[str],
    index: SearchIndex,
    training_feedback: pd.DataFrame,
    all_query_vectors: dict[str, np.ndarray],
    trained_model: dict,
) -> list[str]:
    query_key = normalize_query(query_text)
    query_weights = {
        saved_key: query_weight(query_key, query_vec, saved_key, all_query_vectors.get(saved_key))
        for saved_key in training_feedback["query"].map(normalize_query).unique()
    }
    candidates = []
    for gif_id in all_gif_ids:
        frames = index.frame_vecs_by_gif.get(gif_id)
        best_sim = float(np.max(frames @ query_vec)) if frames is not None and len(frames) else 0.0
        candidates.append({"gif_id": gif_id, "similarity": best_sim})

    feature_matrix = build_candidate_feature_matrix(
        candidates,
        query_text,
        query_vec,
        training_feedback,
        index.gif_vectors,
        all_query_vectors,
        query_weights=query_weights,
        description_vectors=index.description_vectors,
    )
    scored = [
        (cand["gif_id"], explain_prediction(trained_model["estimator"], fv)["probability"])
        for cand, fv in zip(candidates, feature_matrix)
    ]

    scored.sort(key=lambda item: item[1], reverse=True)
    return [gid for gid, _ in scored]


def evaluate_query(
    query_text: str,
    query_vec: np.ndarray,
    ground_truth: dict[str, int],
    all_gif_ids: list[str],
    index: SearchIndex,
    training_feedback: pd.DataFrame,
    all_query_vectors: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, float | None]], np.ndarray | None]:
    """Evaluate all retrieval methods for one held-out query and return fold LR coefs."""
    results: dict[str, dict[str, float | None]] = {}

    baseline_ranked = [c["gif_id"] for c in search_candidates(query_vec, index, mode="baseline")]
    results["CLIP baseline"] = compute_query_metrics(baseline_ranked, ground_truth)

    if index.description_vectors:
        raw_hybrid_ranked = [
            c["gif_id"] for c in search_candidates(query_vec, index, mode="hybrid_raw")
        ]
        results["Description hybrid (raw)"] = compute_query_metrics(raw_hybrid_ranked, ground_truth)

        cal_hybrid_ranked = [
            c["gif_id"] for c in search_candidates(query_vec, index, mode="hybrid_calibrated")
        ]
        results["Description hybrid (calibrated)"] = compute_query_metrics(
            cal_hybrid_ranked, ground_truth
        )

    fold_coef = None
    metric_keys = ["P@5", "P@10", "Recall@5", "Recall@10", "nDCG@5", "nDCG@10", "MRR", "MAP"]

    prepared_examples = None
    prepared_counts = None
    if len(training_feedback) > 0:
        prepared_examples, prepared_counts = prepare_training_examples(
            training_feedback,
            index.gif_vectors,
            all_query_vectors,
            description_vectors=index.description_vectors,
        )

    for method_label, model_type in (
        ("Reranker (LQOO - LR)", "logistic_regression"),
        ("Reranker (LQOO - Ridge)", "ridge"),
    ):
        trained = (
            train_relevance_model(
                training_feedback,
                index.gif_vectors,
                all_query_vectors,
                description_vectors=index.description_vectors,
                prepared_examples=prepared_examples,
                prepared_filtering_counts=prepared_counts,
                model_type=model_type,
            )
            if len(training_feedback) > 0
            else None
        )
        if trained is not None:
            ranked = _score_with_reranker(
                query_text,
                query_vec,
                all_gif_ids,
                index,
                training_feedback,
                all_query_vectors,
                trained,
            )
            results[method_label] = compute_query_metrics(ranked, ground_truth)
            if model_type == "logistic_regression":
                fold_coef = np.ravel(
                    trained["estimator"].named_steps["logistic_regression"].coef_
                ).copy()
        else:
            results[method_label] = {m: None for m in metric_keys}

    return results, fold_coef


def run_benchmark(
    paths: ProjectPaths,
    device: str = DEFAULT_DEVICE,
    save_model: bool = True,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full LQOO benchmark, save CSV reports, and optionally persist full-data reranker."""
    if verbose:
        print("=" * 65)
        print("Nunchy Retrieval Evaluation")
        print("=" * 65)

    index = load_search_index(paths)
    all_gif_ids = sorted(index.gif_vectors.keys())
    if verbose:
        print(f"  {len(index.frame_vectors)} frames | {len(all_gif_ids)} GIFs")
        print(f"  Description vectors: {len(index.description_vectors)} GIFs")

    feedback = load_feedback(paths.feedback_csv)
    if feedback.empty:
        raise RuntimeError("No feedback data found. Rate GIFs in the app first.")

    feedback = feedback.copy()
    feedback["query_key"] = feedback["query"].map(normalize_query)
    feedback["_ts"] = parse_timestamps(feedback["timestamp"]) if "timestamp" in feedback.columns else pd.NaT
    labeled = feedback[feedback["relevance"].isin(["relevant", "not_relevant"])].copy()
    latest = labeled.sort_values("_ts", na_position="first").drop_duplicates(
        subset=["query_key", "gif_id"], keep="last"
    )

    test_queries = []
    for query_key, group in latest.groupby("query_key"):
        gt = {
            row["gif_id"]: (1 if row["relevance"] == "relevant" else 0)
            for _, row in group.iterrows()
        }
        n_rel = sum(v == 1 for v in gt.values())
        n_not_rel = sum(v == 0 for v in gt.values())
        if n_rel >= MIN_RELEVANT and n_not_rel >= MIN_NOT_RELEVANT:
            test_queries.append((query_key, str(group["query"].iloc[0]), gt))

    if not test_queries:
        raise RuntimeError("No queries meet minimum relevant + not_relevant judgment counts.")

    if verbose:
        print(f"\nEvaluating {len(test_queries)} queries (out of {latest['query_key'].nunique()})...")
        print("Loading CLIP and encoding queries...")

    resolved = resolve_device(device)
    all_query_vectors = get_or_encode_queries(
        latest["query"].dropna().astype(str).tolist(),
        cache_path=paths.query_cache_npz,
        model_loader=lambda: load_clip_model(device=resolved)[0],
        device=resolved,
    )

    all_rows = []
    fold_coefs = []
    for query_key, query_text, ground_truth in test_queries:
        query_vec = all_query_vectors[query_key]
        training_feedback = latest[latest["query_key"] != query_key].copy()
        per_method, fold_coef = evaluate_query(
            query_text,
            query_vec,
            ground_truth,
            all_gif_ids,
            index,
            training_feedback,
            all_query_vectors,
        )
        if fold_coef is not None:
            fold_coefs.append(fold_coef)

        n_rel = sum(v == 1 for v in ground_truth.values())
        n_judged = len(ground_truth)
        for method, metrics in per_method.items():
            row = {
                "query": query_text,
                "method": method,
                "relevant_gifs": n_rel,
                "judged_gifs": n_judged,
            }
            row.update(metrics)
            all_rows.append(row)
        if verbose:
            print(f"  ok  {query_text[:55]}")

    results_df = pd.DataFrame(all_rows)
    metric_cols = ["P@5", "P@10", "Recall@5", "Recall@10", "nDCG@5", "nDCG@10", "MRR", "MAP"]

    summary_rows = []
    for method in results_df["method"].unique():
        mdf = results_df[results_df["method"] == method]
        row: dict[str, object] = {"Method": method}
        if verbose:
            print(f"\n  {method}")
        for col in metric_cols:
            vals = pd.to_numeric(mdf[col], errors="coerce").dropna() if col in mdf.columns else pd.Series(dtype=float)
            if len(vals) > 0:
                mean, std = float(vals.mean()), float(vals.std(ddof=1))
                row[col] = round(mean, 4)
                row[f"{col}_std"] = round(std, 4)
                if verbose:
                    print(f"    {col:<10} {mean:.4f} +/- {std:.4f}")
            else:
                row[col] = row[f"{col}_std"] = None
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    feat_rows = []
    if fold_coefs:
        coef_arr = np.array(fold_coefs)
        mean_coef = coef_arr.mean(axis=0)
        std_coef = coef_arr.std(axis=0, ddof=1)
        for idx in np.argsort(np.abs(mean_coef))[::-1]:
            feat_rows.append(
                {
                    "feature": FEATURE_NAMES[idx],
                    "mean_coef": round(float(mean_coef[idx]), 4),
                    "std_coef": round(float(std_coef[idx]), 4),
                }
            )
    feat_df = pd.DataFrame(feat_rows)

    out_dir = output_dir or paths.evaluation_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "results.csv", index=False)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    if not feat_df.empty:
        feat_df.to_csv(out_dir / "feature_importance.csv", index=False)

    if save_model:
        full_model = train_relevance_model(
            latest,
            index.gif_vectors,
            all_query_vectors,
            description_vectors=index.description_vectors,
        )
        if full_model is not None:
            model_path = (out_dir / "reranker.joblib") if output_dir else paths.reranker_artifact
            saved_path = save_reranker(full_model, model_path)
            if verbose:
                print(f"\nSaved full reranker artifact: {saved_path}")

    return results_df, summary_df, feat_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Nunchy LQOO retrieval evaluation.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    parser.add_argument("--no-save-model", action="store_true", help="Skip saving reranker.joblib.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for CSV outputs.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    args = parser.parse_args(argv)
    run_benchmark(
        get_paths(args.root),
        device=args.device,
        save_model=not args.no_save_model,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Streamlit search interface for Nunchy."""

from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.config import CLIP_MODEL_NAME, DEFAULT_DEVICE, get_paths  # noqa: E402
from nunchy.data.index import (  # noqa: E402
    load_feedback,
    load_search_index,
    save_feedback_batch,
)
from nunchy.ranking.features import FEATURE_NAMES  # noqa: E402
from nunchy.ranking.reranker import rerank_candidates, train_relevance_model  # noqa: E402
from nunchy.retrieval.clip_encoder import (  # noqa: E402
    get_or_encode_queries,
    load_clip_model,
    load_query_cache,
)
from nunchy.retrieval.scorer import search_candidates  # noqa: E402
from nunchy.utils import find_gif_file, normalize_query  # noqa: E402

PATHS = get_paths(ROOT)

st.set_page_config(page_title="Nunchy | GIF Search", page_icon="👻", layout="wide")
st.title("👻 Nunchy")
st.caption("Search with natural language and teach the ranking with your GIF ratings.")


@st.cache_resource(show_spinner=False)
def load_index_resource():
    """Load precomputed embeddings and GIF metadata from disk."""
    return load_search_index(PATHS)


@st.cache_resource(show_spinner=False)
def get_shared_query_cache() -> dict:
    return load_query_cache(PATHS.query_cache_npz, model_name=CLIP_MODEL_NAME)


try:
    index = load_index_resource()
except FileNotFoundError:
    st.warning(
        "No search index found yet. Run `python scripts/0_setup_demo.py` for sample GIFs, "
        "or place `.gif` files in `data/incoming/` and run scripts 1 through 4 in `scripts/`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load search resources: {exc}")
    st.stop()

shared_query_cache = get_shared_query_cache()
_CLIP_STATE = {"loaded": False}


@st.cache_resource(show_spinner=False)
def get_clip_model():
    """Load CLIP lazily on the first cache miss and reuse it across reruns and tabs."""
    model, _ = load_clip_model(model_name=CLIP_MODEL_NAME, device=DEFAULT_DEVICE)
    _CLIP_STATE["loaded"] = True
    return model


def encode_single_query(text: str):
    cache = get_or_encode_queries(
        [text],
        cache_path=PATHS.query_cache_npz,
        in_memory_cache=shared_query_cache,
        model_loader=get_clip_model,
        model_name=CLIP_MODEL_NAME,
        device=DEFAULT_DEVICE,
    )
    return cache[normalize_query(text)][None, :]


def feedback_query_vectors(feedback: pd.DataFrame) -> dict:
    labels = feedback[feedback["relevance"].isin(["relevant", "not_relevant"])]
    texts = labels["query"].dropna().astype(str).tolist()
    return get_or_encode_queries(
        texts,
        cache_path=PATHS.query_cache_npz,
        in_memory_cache=shared_query_cache,
        model_loader=get_clip_model,
        model_name=CLIP_MODEL_NAME,
        device=DEFAULT_DEVICE,
    )


@st.cache_resource(show_spinner=False)
def get_trained_reranker(
    feedback_signature: str,
    _feedback: pd.DataFrame,
    _index,
    _query_vectors: dict,
):
    """Train and share the logistic-regression reranker across tabs for the same feedback."""
    del feedback_signature
    return train_relevance_model(
        _feedback,
        _index.gif_vectors,
        _query_vectors,
        description_vectors=_index.description_vectors,
    )


def personalize_results(results: list[dict], query: str, query_vector, feedback: pd.DataFrame):
    query_vectors = feedback_query_vectors(feedback)
    feedback_signature = hashlib.sha256(
        pd.util.hash_pandas_object(feedback, index=True).values.tobytes()
    ).hexdigest()
    trained = get_trained_reranker(feedback_signature, feedback, index, query_vectors)

    reranked = rerank_candidates(
        results,
        query,
        query_vector,
        feedback,
        index,
        query_vectors,
        trained,
    )
    return reranked, trained


@st.cache_data(show_spinner=False)
def _load_gif_base64(path_str: str) -> str:
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def display_gif(path: Path, width: int = 300) -> None:
    # Render raw GIF bytes so Streamlit's st.image resizer does not strip animation frames.
    encoded = _load_gif_base64(str(path))
    st.markdown(
        f'<img src="data:image/gif;base64,{encoded}" width="{width}" '
        'loading="lazy" style="max-width:100%;height:auto;" />',
        unsafe_allow_html=True,
    )


def feedback_widget_key(query: str, gif_id: str) -> str:
    query_hash = hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()[:12]
    return f"feedback_{query_hash}_{gif_id}"


for key, default in (
    ("nunchy_results", []),
    ("nunchy_query", ""),
    ("nunchy_top_k", 5),
    ("nunchy_feedback_notice", ""),
):
    if key not in st.session_state:
        st.session_state[key] = default

try:
    feedback = load_feedback(PATHS.feedback_csv)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Could not load saved relevance feedback: {exc}")
    st.stop()

unique_gif_count = int(index.metadata["gif_id"].nunique())
if unique_gif_count < 1:
    st.error("The GIF metadata contains no usable GIF IDs.")
    st.stop()

max_results = min(20, unique_gif_count)

with st.form("search_form"):
    query = st.text_input(
        "Describe the reaction you're looking for",
        placeholder="e.g. sir asked for homework but I haven't done it",
    )
    col_k, col_mode = st.columns([2, 1])
    with col_k:
        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=max_results,
            value=min(5, max_results),
        )
    with col_mode:
        scoring_mode = st.selectbox(
            "Base retrieval mode",
            options=("baseline", "hybrid_calibrated"),
            format_func=lambda m: (
                "CLIP frames (baseline)"
                if m == "baseline"
                else "CLIP frames + descriptions (calibrated)"
            ),
        )
    search_clicked = st.form_submit_button("Find GIFs", type="primary")

if search_clicked:
    if not query.strip():
        st.warning("Enter a search query first.")
    else:
        try:
            spinner_msg = (
                "Searching..."
                if normalize_query(query.strip()) in shared_query_cache or _CLIP_STATE["loaded"]
                else "Loading CLIP text encoder (first uncached query only)..."
            )
            with st.spinner(spinner_msg):
                query_vector = encode_single_query(query.strip())
                results = search_candidates(query_vector, index, mode=scoring_mode)

            st.session_state["nunchy_query"] = query.strip()
            st.session_state["nunchy_query_vector"] = query_vector
            st.session_state["nunchy_top_k"] = top_k
            st.session_state["nunchy_results"] = results
            st.session_state["nunchy_feedback_notice"] = ""

            if not results:
                st.error("No GIF IDs matched between the frame index and GIF metadata.")
                st.write(f"GIF metadata IDs: {index.metadata['gif_id'].nunique()}")
                st.write(f"Frame index IDs: {index.frame_metadata['gif_id'].nunique()}")
            else:
                st.success(f"Found {len(results)} GIF candidates.")
        except Exception as exc:
            st.error("Search failed.")
            st.exception(exc)

if st.session_state.get("nunchy_feedback_notice"):
    st.success(st.session_state["nunchy_feedback_notice"])

results = st.session_state.get("nunchy_results", [])
active_query = st.session_state.get("nunchy_query", "")

if results:
    st.subheader(f'Results for: “{active_query}”')
    query_vector = st.session_state.get("nunchy_query_vector")
    if query_vector is None:
        query_vector = encode_single_query(active_query)
        st.session_state["nunchy_query_vector"] = query_vector
    results, trained_model = personalize_results(results, active_query, query_vector, feedback)
    top_k = st.session_state.get("nunchy_top_k", 5)
    results = results[:top_k]

    if trained_model:
        st.caption(
            f"Logistic regression learned from {trained_model['examples']} rated examples "
            f"({trained_model['relevant']} relevant, {trained_model['not_relevant']} not relevant). "
            "Scores are predicted relevance probabilities."
        )
    else:
        st.info(
            "The relevance model needs at least 4 usable labeled examples across both classes. "
            "Showing the original CLIP ranking until enough feedback is available."
        )
    st.caption(
        "Choose a rating for each GIF, then save them all together. Ratings are used to retrain "
        "the model; Unsure is saved but not used as a training label."
    )

    rating_values = {
        "Not rated": None,
        "👍 Relevant": "relevant",
        "👎 Not relevant": "not_relevant",
        "🤔 Unsure": "unsure",
    }
    label_to_option = {value: option for option, value in rating_values.items() if value}
    columns_per_row = 3

    with st.form("feedback_form"):
        for start in range(0, len(results), columns_per_row):
            columns = st.columns(columns_per_row)
            for offset, (column, result) in enumerate(
                zip(columns, results[start : start + columns_per_row])
            ):
                result_number = start + offset + 1
                with column:
                    st.markdown(f"**#{result_number} · {result['gif_id']}**")
                    gif_path = find_gif_file(PATHS.raw_dir, result.get("filename"), result["gif_id"])
                    if gif_path is None:
                        st.warning(
                            "GIF preview not found in data/raw. "
                            f"Metadata filename: {result.get('filename', '')}"
                        )
                    else:
                        display_gif(gif_path)

                    st.caption(
                        f"CLIP similarity: {result['similarity']:.4f} · "
                        + (
                            f"Predicted relevance: {result['relevance_probability']:.2%}"
                            if trained_model
                            else "Original CLIP order (model awaiting feedback)"
                        )
                    )
                    if result.get("category"):
                        st.write(f"**Category:** {result['category']}")
                    if trained_model:
                        with st.expander("How this relevance prediction is calculated"):
                            st.latex(
                                r"z=b+\sum_j\beta_j\left(\frac{x_j-\mu_j}{\sigma_j}\right),"
                                r"\qquad P(\mathrm{Relevant})=\frac{1}{1+e^{-z}}"
                            )
                            scaler = trained_model["estimator"].named_steps["scale"]
                            classifier = trained_model["estimator"].named_steps["logistic_regression"]
                            calculation = pd.DataFrame(
                                {
                                    "Feature": FEATURE_NAMES,
                                    "Input (x)": result["prediction_features"],
                                    "Training mean (μ)": scaler.mean_,
                                    "Training scale (σ)": scaler.scale_,
                                    "Standardized value": result["prediction_standardized"],
                                    "Weight (β)": classifier.coef_[0],
                                    "Contribution (β × standardized value)": result[
                                        "prediction_contributions"
                                    ],
                                }
                            )
                            st.dataframe(
                                calculation.style.format(
                                    {
                                        "Input (x)": "{:.4f}",
                                        "Training mean (μ)": "{:.4f}",
                                        "Training scale (σ)": "{:.4f}",
                                        "Standardized value": "{:.4f}",
                                        "Weight (β)": "{:.4f}",
                                        "Contribution (β × standardized value)": "{:.4f}",
                                    }
                                ),
                                hide_index=True,
                            )
                            st.code(
                                f"z = {result['prediction_intercept']:.4f} + "
                                f"({' + '.join(f'{v:+.4f}' for v in result['prediction_contributions'])})"
                                f" = {result['prediction_logit']:.4f}\n"
                                f"P(Relevant) = 1 / (1 + e^(-z)) = "
                                f"{result['relevance_probability']:.2%}",
                                language="text",
                            )

                    existing_judgment = feedback.loc[
                        feedback["query"].map(normalize_query).eq(normalize_query(active_query))
                        & feedback["gif_id"].eq(result["gif_id"]),
                        "relevance",
                    ]
                    saved_label = existing_judgment.iloc[-1] if not existing_judgment.empty else None
                    widget_key = feedback_widget_key(active_query, result["gif_id"])
                    if widget_key not in st.session_state:
                        st.session_state[widget_key] = label_to_option.get(saved_label, "Not rated")
                    st.radio(
                        "How does this GIF fit?",
                        options=tuple(rating_values),
                        key=widget_key,
                        horizontal=True,
                        label_visibility="collapsed",
                    )

        feedback_save_clicked = st.form_submit_button(
            "Save ratings",
            type="primary",
            use_container_width=True,
        )

    if feedback_save_clicked:
        ratings = [
            (result, rating_values[st.session_state[feedback_widget_key(active_query, result["gif_id"])]])
            for result in results
        ]
        ratings = [(result, label) for result, label in ratings if label is not None]
        if not ratings:
            st.warning("Select at least one rating before saving.")
        else:
            try:
                save_feedback_batch(PATHS.feedback_csv, active_query, ratings)
                st.session_state["nunchy_feedback_notice"] = (
                    f"Saved {len(ratings)} rating(s). Your search ranking has been updated."
                )
                st.rerun()
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not save feedback: {exc}")

elif not search_clicked:
    st.info("Enter a description above and select **Find GIFs** to search.")

with st.expander("Saved relevance feedback"):
    if PATHS.feedback_csv.exists():
        try:
            saved_df = pd.read_csv(PATHS.feedback_csv)
            st.write(f"Saved judgments: {len(saved_df)}")
            if not saved_df.empty:
                st.dataframe(saved_df.tail(20), use_container_width=True)
                st.download_button(
                    "Download feedback CSV",
                    data=saved_df.to_csv(index=False).encode("utf-8"),
                    file_name="relevance_feedback.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.warning(f"Could not read feedback file: {exc}")
    else:
        st.write("No judgments saved yet.")

with st.expander("Index diagnostics"):
    st.write(f"GIF metadata rows: {len(index.metadata)}")
    st.write(f"Unique GIF IDs in GIF metadata: {index.metadata['gif_id'].nunique()}")
    st.write(f"Indexed frames: {len(index.frame_metadata)}")
    st.write(f"Unique GIF IDs in frame index: {index.frame_metadata['gif_id'].nunique()}")
    st.write(f"Description embeddings loaded: {len(index.description_vectors)}")
    st.write(f"Cached query embeddings: {len(shared_query_cache)}")
    st.write(
        "CLIP model status: "
        + ("loaded" if _CLIP_STATE["loaded"] else "lazy (loads on first uncached query)")
    )
    st.write(f"Raw GIF files found: {len(list(PATHS.raw_dir.glob('*.gif')))}")

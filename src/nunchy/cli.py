"""Command-line interface for Nunchy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from nunchy.config import DEFAULT_DEVICE, get_paths, resolve_device  # noqa: E402
from nunchy.data.demo import setup_demo_workspace
from nunchy.data.frames import extract_frames
from nunchy.data.index import build_clip_index, load_feedback, load_search_index
from nunchy.data.ingest import import_gifs
from nunchy.data.metadata import build_metadata
from nunchy.evaluation.benchmark import run_benchmark
from nunchy.ranking.reranker import rerank_candidates, train_relevance_model
from nunchy.retrieval.clip_encoder import get_or_encode_queries, load_clip_model
from nunchy.retrieval.scorer import search_candidates
from nunchy.utils import normalize_query


def _cmd_search(args: argparse.Namespace) -> int:
    paths = get_paths(args.root)
    device = resolve_device(args.device)
    index = load_search_index(paths)

    loaded_model = None

    def _get_model():
        nonlocal loaded_model
        if loaded_model is None:
            loaded_model, _ = load_clip_model(device=device)
        return loaded_model

    query_text = args.query.strip()
    texts_to_encode = [query_text]
    feedback = None
    if not args.no_rerank:
        feedback = load_feedback(paths.feedback_csv)
        labeled = feedback[feedback["relevance"].isin(["relevant", "not_relevant"])]
        texts_to_encode.extend(labeled["query"].dropna().astype(str).tolist())

    q_vecs = get_or_encode_queries(
        texts_to_encode,
        cache_path=paths.query_cache_npz,
        model_loader=_get_model,
        device=device,
    )
    query_vec = q_vecs[normalize_query(query_text)]
    candidates = search_candidates(query_vec, index, mode=args.mode)

    trained = None
    if not args.no_rerank and feedback is not None:
        trained = train_relevance_model(
            feedback,
            index.gif_vectors,
            q_vecs,
            description_vectors=index.description_vectors,
        )
        candidates = rerank_candidates(
            candidates, query_text, query_vec, feedback, index, q_vecs, trained
        )

    print(f"Query: {args.query!r} | Reranker: {'active' if trained else 'inactive'}")
    for rank, item in enumerate(candidates[: args.top_k], start=1):
        prob = item.get("relevance_probability")
        prob_str = f" | p(rel)={prob:.2%}" if prob is not None else ""
        print(f"  {rank}. {item['gif_id']} ({item['filename']}) | clip={item['similarity']:.4f}{prob_str}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    paths = get_paths(args.root)
    device = resolve_device(args.device)
    if paths.incoming_dir.is_dir() and any(paths.incoming_dir.iterdir()):
        import_gifs(paths.incoming_dir, paths.raw_dir)
    extract_frames(paths.raw_dir, paths.frames_dir, force=args.force)
    build_metadata(
        paths.raw_dir,
        paths.frames_dir,
        paths.descriptions_csv,
        paths.gif_metadata_csv,
        root=paths.root,
    )
    build_clip_index(paths, device=device)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    paths = get_paths(args.root)
    device = resolve_device(args.device)
    setup_demo_workspace(paths, device=device, build_index=True)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    paths = get_paths(args.root)
    device = resolve_device(args.device)
    run_benchmark(
        paths,
        device=device,
        save_model=not args.no_save_model,
        output_dir=args.output_dir,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nunchy", description="Semantic GIF retrieval CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_cmd = subparsers.add_parser("search", help="Search indexed GIFs from a text query.")
    search_cmd.add_argument("query", help="Natural-language reaction query.")
    search_cmd.add_argument("--top-k", type=int, default=5, help="Number of results to show.")
    search_cmd.add_argument(
        "--mode",
        choices=("baseline", "hybrid_raw", "hybrid_calibrated"),
        default="baseline",
        help="Base CLIP scoring mode before reranking.",
    )
    search_cmd.add_argument("--no-rerank", action="store_true", help="Disable feedback reranking.")
    search_cmd.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    search_cmd.add_argument("--root", type=Path, default=None, help="Project root directory.")

    build_cmd = subparsers.add_parser("build", help="Run import, frame extraction, metadata, and CLIP indexing.")
    build_cmd.add_argument("--force", action="store_true", help="Re-extract all GIF frames.")
    build_cmd.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    build_cmd.add_argument("--root", type=Path, default=None, help="Project root directory.")

    demo_cmd = subparsers.add_parser("setup-demo", help="Create sample GIFs and build a demo index.")
    demo_cmd.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    demo_cmd.add_argument("--root", type=Path, default=None, help="Project root directory.")

    eval_cmd = subparsers.add_parser("eval", help="Run leave-one-query-out benchmark.")
    eval_cmd.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    eval_cmd.add_argument("--no-save-model", action="store_true", help="Skip saving reranker.joblib.")
    eval_cmd.add_argument("--output-dir", type=Path, default=None, help="Directory for CSV outputs.")
    eval_cmd.add_argument("--root", type=Path, default=None, help="Project root directory.")

    args = parser.parse_args(argv)
    if args.command == "search":
        return _cmd_search(args)
    if args.command == "build":
        return _cmd_build(args)
    if args.command == "setup-demo":
        return _cmd_demo(args)
    if args.command == "eval":
        return _cmd_eval(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

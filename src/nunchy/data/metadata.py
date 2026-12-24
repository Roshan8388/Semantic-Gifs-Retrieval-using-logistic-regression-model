"""Build metadata_with_descriptions.csv from raw GIFs and descriptions.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nunchy.config import get_paths
from nunchy.utils import normalize_gif_id


def load_descriptions(descriptions_path: Path, verbose: bool = True) -> dict[str, str]:
    """Load normalized gif_id -> description mappings from descriptions_path."""
    if not descriptions_path.exists():
        if verbose:
            print(f"NOTE: {descriptions_path} not found -- descriptions will be blank.")
        return {}

    desc_df = pd.read_csv(descriptions_path)
    if not {"gif_id", "description"}.issubset(desc_df.columns):
        if verbose:
            print("WARNING: descriptions.csv is missing gif_id or description columns.")
        return {}

    desc_df = desc_df.copy()
    desc_df["gif_id"] = desc_df["gif_id"].map(normalize_gif_id)
    desc_df = desc_df[desc_df["gif_id"] != ""].drop_duplicates(subset=["gif_id"], keep="last")
    desc_df["description"] = desc_df["description"].fillna("").astype(str).str.strip()
    return dict(zip(desc_df["gif_id"], desc_df["description"]))


def build_metadata(
    raw_dir: Path,
    frames_dir: Path,
    descriptions_path: Path,
    output_path: Path,
    root: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Scan raw_dir and merge sampled frame paths and descriptions into CSV."""
    anchor = root or raw_dir.parent.parent
    descriptions = load_descriptions(descriptions_path, verbose=verbose)

    rows = []
    for gif_path in sorted(raw_dir.glob("gif_*.gif")):
        gif_id = normalize_gif_id(gif_path.stem)
        frames = sorted((frames_dir / gif_path.stem).glob("*.jpg"))
        frame_rels = []
        for frame in frames:
            try:
                frame_rels.append(frame.relative_to(anchor).as_posix())
            except ValueError:
                frame_rels.append(frame.as_posix())
        rows.append(
            {
                "gif_id": gif_id,
                "filename": gif_path.name,
                "frame_paths": ";".join(frame_rels),
                "description": descriptions.get(gif_id, ""),
            }
        )

    if not rows:
        raise ValueError(f"No gif_*.gif files found in {raw_dir}. Run nunchy-import first.")

    df = pd.DataFrame(rows)
    if df["gif_id"].duplicated().any():
        raise ValueError("Duplicate GIF IDs detected.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    missing = df.loc[df["description"].str.len() == 0, "gif_id"].tolist()
    if verbose:
        print(f"Saved:             {output_path}")
        print(f"Total GIFs:        {len(df)}")
        print(f"With descriptions: {len(df) - len(missing)}")
        print(f"Missing descs:     {len(missing)}")
        if missing:
            print(f"Missing IDs:       {missing}")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build metadata_with_descriptions.csv.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    args = parser.parse_args(argv)
    paths = get_paths(args.root)
    build_metadata(
        paths.raw_dir,
        paths.frames_dir,
        paths.descriptions_csv,
        paths.gif_metadata_csv,
        root=paths.root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

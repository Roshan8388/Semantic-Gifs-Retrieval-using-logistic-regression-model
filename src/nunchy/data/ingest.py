"""Import and validate GIFs from data/incoming/ into data/raw/."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from nunchy.config import get_paths


def sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_gif(path: Path) -> bool:
    """Return True if path is a readable GIF with at least one frame."""
    try:
        with Image.open(path) as image:
            return image.format == "GIF" and getattr(image, "n_frames", 1) >= 1
    except (UnidentifiedImageError, OSError):
        return False


def import_gifs(incoming_dir: Path, raw_dir: Path, verbose: bool = True) -> dict[str, int]:
    """Validate, deduplicate by SHA-256, and copy new GIFs into raw_dir."""
    if not incoming_dir.is_dir():
        raise FileNotFoundError(f"Incoming GIF directory not found: {incoming_dir}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_hashes = {sha256(p) for p in raw_dir.iterdir() if p.is_file()}

    existing_ids: list[int] = []
    for path in raw_dir.iterdir():
        if path.is_file() and path.stem.startswith("gif_"):
            try:
                existing_ids.append(int(path.stem.split("_")[1]))
            except (ValueError, IndexError):
                continue

    next_id = max([0, *existing_ids]) + 1
    files = sorted(p for p in incoming_dir.iterdir() if p.is_file())
    imported = duplicates = invalid = 0

    for src in files:
        if not is_valid_gif(src):
            if verbose:
                print(f"INVALID:    {src.name}")
            invalid += 1
            continue

        digest = sha256(src)
        if digest in existing_hashes:
            if verbose:
                print(f"DUPLICATE:  {src.name}")
            duplicates += 1
            continue

        while True:
            dest = raw_dir / f"gif_{next_id:03d}.gif"
            next_id += 1
            if not dest.exists():
                break

        shutil.copy2(src, dest)
        existing_hashes.add(digest)
        imported += 1
        if verbose:
            print(f"IMPORTED:   {src.name} -> {dest.name}")

    total_raw = sum(1 for p in raw_dir.iterdir() if p.is_file())
    if verbose:
        print("\n--- SUMMARY ---")
        print(f"Scanned:      {len(files)}")
        print(f"Imported:     {imported}")
        print(f"Duplicate:    {duplicates}")
        print(f"Invalid:      {invalid}")
        print(f"Total in raw: {total_raw}")

    return {
        "scanned": len(files),
        "imported": imported,
        "duplicates": duplicates,
        "invalid": invalid,
        "total_raw": total_raw,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and import incoming GIFs.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    args = parser.parse_args(argv)
    paths = get_paths(args.root)
    import_gifs(paths.incoming_dir, paths.raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

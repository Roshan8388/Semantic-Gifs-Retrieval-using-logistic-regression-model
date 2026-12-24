"""Sample representative frames (start, middle, end) from normalized GIFs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageSequence

from nunchy.config import get_paths


def extract_frames(
    raw_dir: Path,
    frames_dir: Path,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, int]:
    """Extract start, middle, and end JPG frames for each gif_*.gif in raw_dir."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw GIF directory not found: {raw_dir}")

    processed = skipped = errors = 0
    for gif_path in sorted(raw_dir.glob("gif_*.gif")):
        output_dir = frames_dir / gif_path.stem
        if not force and output_dir.exists() and list(output_dir.glob("*.jpg")):
            skipped += 1
            continue

        try:
            with Image.open(gif_path) as gif:
                frames = list(ImageSequence.Iterator(gif))
                if not frames:
                    if verbose:
                        print(f"SKIPPED (no frames): {gif_path.name}")
                    continue

                indices = sorted({0, len(frames) // 2, len(frames) - 1})
                output_dir.mkdir(parents=True, exist_ok=True)
                if force:
                    for stale in output_dir.glob("*.jpg"):
                        stale.unlink()

                for index in indices:
                    frame = frames[index].convert("RGB")
                    frame.save(output_dir / f"frame_{index:03d}.jpg", quality=90)

                processed += 1
                if verbose:
                    print(f"EXTRACTED: {gif_path.name} ({len(indices)} frames)")
        except Exception as exc:
            if verbose:
                print(f"ERROR:     {gif_path.name}: {exc}")
            errors += 1

    if verbose:
        print("\n--- SUMMARY ---")
        print(f"Extracted: {processed}")
        print(f"Skipped (already done): {skipped}  -- pass --force to re-extract all")
        print(f"Errors:    {errors}")

    return {"extracted": processed, "skipped": skipped, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract sample frames from raw GIFs.")
    parser.add_argument("--force", action="store_true", help="Re-extract all GIFs from scratch.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    args = parser.parse_args(argv)
    paths = get_paths(args.root)
    extract_frames(paths.raw_dir, paths.frames_dir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

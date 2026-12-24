"""Create a small synthetic demo GIF dataset for quick local testing."""

from __future__ import annotations

import pandas as pd
from PIL import Image, ImageDraw

from nunchy.config import DEFAULT_DEVICE, ProjectPaths
from nunchy.data.frames import extract_frames
from nunchy.data.index import build_clip_index
from nunchy.data.ingest import import_gifs
from nunchy.data.metadata import build_metadata

_DEMO_SPECS = [
    ("demo_happy_sun.gif", (255, 220, 70), (255, 140, 0), "A bright sunny yellow face smiling happily"),
    ("demo_angry_red.gif", (215, 45, 45), (120, 10, 10), "An intense red flash showing anger and frustration"),
    ("demo_calm_ocean.gif", (45, 140, 215), (180, 230, 255), "Cool blue ocean waves moving calmly"),
    ("demo_confused_purple.gif", (145, 85, 200), (235, 210, 255), "Spinning purple geometric pattern suggesting confusion"),
    ("demo_celebration_green.gif", (55, 195, 105), (255, 240, 90), "Energetic green confetti celebrating a win"),
    ("demo_sad_rain.gif", (75, 95, 125), (160, 180, 205), "Muted grey-blue rain falling slowly in a sad mood"),
]


def _write_animated_gif(path, bg_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int]) -> None:
    frames = []
    size = 160
    for step in range(4):
        img = Image.new("RGB", (size, size), color=bg_rgb)
        draw = ImageDraw.Draw(img)
        offset = step * 18
        draw.ellipse(
            [24 + offset // 2, 24 + offset // 2, 100 + offset // 2, 100 + offset // 2],
            fill=accent_rgb,
        )
        frames.append(img)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        format="GIF",
        duration=160,
        loop=0,
    )


def setup_demo_workspace(
    paths: ProjectPaths,
    device: str = DEFAULT_DEVICE,
    build_index: bool = True,
    verbose: bool = True,
) -> dict[str, int]:
    """Populate sample GIFs if none exist yet and run the indexing pipeline."""
    existing_gifs = list(paths.raw_dir.glob("*.gif")) if paths.raw_dir.exists() else []
    existing_incoming = list(paths.incoming_dir.glob("*.gif")) if paths.incoming_dir.exists() else []

    if existing_gifs or existing_incoming:
        raise FileExistsError(
            "Workspace already contains GIFs in data/incoming or data/raw. "
            "Use `nunchy build` to index your existing collection."
        )

    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)

    for filename, bg_rgb, accent_rgb, _ in _DEMO_SPECS:
        _write_animated_gif(paths.incoming_dir / filename, bg_rgb, accent_rgb)

    ingest_stats = import_gifs(paths.incoming_dir, paths.raw_dir, verbose=verbose)
    extract_frames(paths.raw_dir, paths.frames_dir, force=True, verbose=verbose)

    desc_rows = [
        {"gif_id": f"gif_{idx:03d}", "description": desc}
        for idx, (_, _, _, desc) in enumerate(_DEMO_SPECS, start=1)
    ]
    pd.DataFrame(desc_rows).to_csv(paths.descriptions_csv, index=False)

    build_metadata(
        paths.raw_dir,
        paths.frames_dir,
        paths.descriptions_csv,
        paths.gif_metadata_csv,
        root=paths.root,
        verbose=verbose,
    )
    if build_index:
        build_clip_index(paths, device=device, verbose=verbose)

    return ingest_stats

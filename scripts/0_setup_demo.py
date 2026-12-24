"""Create a small sample GIF dataset and build the CLIP index for quick testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.config import DEFAULT_DEVICE, get_paths, resolve_device  # noqa: E402
from nunchy.data.demo import setup_demo_workspace  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Create sample GIFs and build a demo index.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device (auto, cpu, cuda, mps).")
    args = parser.parse_args()
    paths = get_paths(ROOT)
    setup_demo_workspace(paths, device=resolve_device(args.device), build_index=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

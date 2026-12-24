"""Backward-compatible entrypoint for extracting sampled GIF frames."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.data.frames import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

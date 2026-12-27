"""Backward-compatible entrypoint for running Nunchy's LQOO retrieval benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nunchy.evaluation.benchmark import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

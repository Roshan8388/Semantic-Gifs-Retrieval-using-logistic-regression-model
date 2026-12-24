"""Shared ID, query, and file lookup helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def normalize_gif_id(value: object) -> str:
    """Normalize a GIF identifier (handles numeric float strings like '12.0')."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text.lower()


def normalize_query(value: object) -> str:
    """Case-fold and collapse whitespace for consistent query matching."""
    return " ".join(str(value).casefold().split())


def parse_timestamps(values: pd.Series | object) -> pd.Series:
    """Parse mixed ISO-8601 timestamps (with/without fractional seconds or timezone) to UTC."""
    try:
        return pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce")
    except (ValueError, TypeError):
        return pd.to_datetime(values, format="mixed", utc=True, errors="coerce")


def find_gif_file(raw_dir: Path, filename: object, gif_id: object) -> Path | None:
    """Resolve a GIF file inside raw_dir by filename first, then by normalized ID."""
    if pd.notna(filename):
        candidate = raw_dir / Path(str(filename)).name
        if candidate.is_file():
            return candidate

    target_id = normalize_gif_id(gif_id)
    if target_id and raw_dir.is_dir():
        for candidate in raw_dir.glob("*.gif"):
            if normalize_gif_id(candidate.stem) == target_id:
                return candidate
    return None

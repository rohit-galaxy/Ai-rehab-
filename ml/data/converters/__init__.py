"""Dataset converters. Each module exposes `convert(root: Path, cfg: dict) -> list[Clip]`."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from ml.schema import Clip

CONVERTERS = {
    "rehab24_6": "ml.data.converters.rehab24_6",
    "kimore": "ml.data.converters.kimore",
    "ui_prmd": "ml.data.converters.ui_prmd",
    "video_folder": "ml.data.converters.video_folder",
}


def convert(name: str, root: str | Path, cfg: dict | None = None) -> list[Clip]:
    if name not in CONVERTERS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(CONVERTERS)}")
    return import_module(CONVERTERS[name]).convert(Path(root), cfg or {})


def require_columns(df, columns: dict[str, str], source: str) -> None:
    """Fail with the actual header when a release renames its annotation columns."""
    missing = [v for v in columns.values() if v not in df.columns]
    if missing:
        raise KeyError(
            f"{source}: columns {missing} not found. Available: {list(df.columns)}. "
            "Override them under `columns:` for this dataset in ml/params.yaml."
        )

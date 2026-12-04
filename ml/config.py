from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PARAMS = ROOT / "ml" / "params.yaml"


@lru_cache
def params() -> dict:
    with open(PARAMS) as f:
        return yaml.safe_load(f)


def path(rel: str) -> Path:
    p = Path(rel)
    p = p if p.is_absolute() else ROOT / p
    if rel.startswith("ml/artifacts"):
        p.parent.mkdir(parents=True, exist_ok=True)
    return p

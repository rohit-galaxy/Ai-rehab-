"""Thin experiment-tracking wrapper: MLflow when installed, JSON files always.

The JSON metrics are what DVC and the CI gates read; MLflow is for browsing runs
(`mlflow ui --backend-store-uri sqlite:///ml/mlflow.db`).
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

from ml.config import ROOT

METRICS_DIR = ROOT / "ml" / "artifacts" / "metrics"


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _flatten(v, f"{key}.")
        elif isinstance(v, (int, float)) and v == v:
            out[key] = float(v)
    return out


class Run:
    def __init__(self, mlflow_mod):
        self._mlflow = mlflow_mod

    def log_params(self, params: dict) -> None:
        if self._mlflow:
            self._mlflow.log_params({k: str(v)[:250] for k, v in _flatten_any(params).items()})

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        if self._mlflow:
            self._mlflow.log_metrics(_flatten(metrics), step=step)

    def log_artifact(self, path: str | Path) -> None:
        if self._mlflow and Path(path).exists():
            self._mlflow.log_artifact(str(path))


def _flatten_any(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flatten_any(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


@contextmanager
def run(experiment: str, run_name: str, params: dict | None = None):
    try:
        import mlflow

        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'ml' / 'mlflow.db'}"))
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            r = Run(mlflow)
            if params:
                r.log_params(params)
            yield r
    except ImportError:
        yield Run(None)


def write_metrics(name: str, metrics: dict) -> Path:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = METRICS_DIR / f"{name}.json"
    out.write_text(json.dumps(metrics, indent=2, sort_keys=True, default=float))
    return out

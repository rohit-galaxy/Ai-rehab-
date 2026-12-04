"""Evaluate the baseline ladder (rules engine, LightGBM) on the frozen test split.

    python -m ml.baselines.run
"""

from __future__ import annotations

import json

import numpy as np

from ml.baselines.lgbm import LGBMPredictor
from ml.baselines.rules_engine import run_rules
from ml.config import params, path
from ml.data.build import load_split
from ml.eval.evaluate import ClipPrediction, evaluate
from ml.exercises import SPECS
from ml.schema import FAULTS, PHASES, Clip
from ml.tracking import run, write_metrics


class RulesPredictor:
    """The production engine. It is told the exercise, so it has no recognition metrics."""

    name = "rules"

    def predict(self, clip: Clip) -> ClipPrediction:
        if clip.exercise_id not in SPECS:
            return ClipPrediction()
        r = run_rules(clip)
        phase = np.eye(len(PHASES))[r.phase]
        faults = ((r.faults[:, None] >> np.arange(len(FAULTS))) & 1).astype(float)
        return ClipPrediction(phase_probs=phase, fault_probs=faults, clip_score=r.form_score, rep_count=r.rep_count)


def main() -> None:
    p = params()
    test = load_split("test")
    results = {}
    with run("pose-baselines", "rules") as r:
        results["rules"] = evaluate(RulesPredictor(), test)
        r.log_metrics(results["rules"])
    w = p["window"]
    with run("pose-baselines", "lightgbm", {"window": w}) as r:
        model = LGBMPredictor(w["length"], w["stride"], w["min_fault_frames"]).fit(load_split("train"), load_split("val"))
        results["lightgbm"] = evaluate(model, test)
        r.log_metrics(results["lightgbm"])
        model.save(path("ml/artifacts/lgbm_baseline.joblib"))
    write_metrics("baselines", results)
    keys = ["exercise_macro_f1", "phase_macro_f1", "fault_macro_f1", "rep_count_mae", "score_mae", "score_spearman"]
    print(json.dumps({m: {k: round(v[k], 3) for k in keys if k in v} for m, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()

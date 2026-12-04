"""Full model ladder: every backbone, scratch vs pretrained, plus a label-scarcity run.

Writes ml/artifacts/metrics/ladder.json and docs/results.md (the portfolio results table).

    python -m ml.train.ladder                       # full config (Colab GPU)
    python -m ml.train.ladder --quick               # short CPU run for a smoke result
"""

from __future__ import annotations

import argparse
import json

from ml.config import ROOT, params
from ml.tracking import METRICS_DIR, write_metrics
from ml.train.pretrain import pretrain
from ml.train.train_pose import train

COLUMNS = [
    ("exercise_macro_f1", "Exercise F1"), ("phase_macro_f1", "Phase F1"), ("fault_macro_f1", "Fault F1"),
    ("rep_count_mae", "Rep MAE"), ("score_mae", "Score MAE"), ("score_spearman", "Score rho"), ("correct_auc", "Correct AUC"),
    ("exercise_ece", "ECE"), ("n_params", "Params"),
]


def fmt(v, key: str) -> str:
    if v is None or v != v:
        return "n/a"
    if key == "n_params":
        return f"{v / 1000:.0f}k"
    return f"{v:.3f}"


def results_table(rows: dict[str, dict], dataset: str | None = None) -> str:
    """dataset=None: the headline metrics (real data). Otherwise one dataset's own metrics."""
    if dataset:
        rows = {n: m["by_dataset"][dataset] | {"n_params": m.get("n_params")} for n, m in rows.items() if dataset in m.get("by_dataset", {})}
    head = "| Model | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 1)
    lines = [head, sep]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt(m.get(k), k) for k, _ in COLUMNS) + " |")
    return "\n".join(lines)


HEADLINE = params().get("eval", {}).get("headline_dataset", "all")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few epochs on capped windows (CPU smoke run)")
    ap.add_argument("--backbones", default="tcn,gru,stgcn,transformer")
    ap.add_argument("--label-fraction", type=float, default=0.1)
    a = ap.parse_args()
    p = params()
    epochs = 6 if a.quick else p["train"]["epochs"]
    pre_epochs = 4 if a.quick else p["pretrain"]["epochs"]
    cap = 6000 if a.quick else None

    results: dict[str, dict] = {}
    baselines = METRICS_DIR / "baselines.json"
    if baselines.exists():
        for k, v in json.loads(baselines.read_text()).items():
            results[f"{k} (baseline)"] = v

    for bb in a.backbones.split(","):
        enc = f"ml/artifacts/pretrained_{bb}.pt"
        pretrain(bb, pre_epochs, enc, cap)
        results[bb] = train(bb, epochs, None, 1.0, cap, out=None)
        results[f"{bb} + pretrain"] = train(bb, epochs, enc, 1.0, cap, out=f"ml/artifacts/pose_{bb}.pt")
        if bb == "tcn":
            f = a.label_fraction
            results[f"tcn @ {f:g} labels"] = train(bb, epochs, None, f, cap, out=None)
            results[f"tcn + pretrain @ {f:g} labels"] = train(bb, epochs, enc, f, cap, out=None)

    write_metrics("ladder", results)
    md = [
        "# Pose model results",
        "",
        f"Frozen test split, feature version `pose_v2`. Run mode: {'quick CPU smoke run' if a.quick else 'full config'} "
        f"({epochs} epochs{f', {cap} windows/epoch' if cap else ''}).",
        "Rules are told the exercise, so they have no recognition or calibration numbers.",
        "",
        f"## Headline: {HEADLINE} test split (real recordings)",
        "",
        results_table(results),
        "",
        "UI-PRMD has no phase, fault or rep labels, so those columns are n/a here. Phase, fault and rep metrics "
        "come from synthetic data only, shown below. The rules engine does not cover UI-PRMD movements.",
        "",
        "## Synthetic test split (generator clips, labels from clean geometry)",
        "",
        results_table(results, "synthetic"),
        "",
        "Score MAE for the rules engine compares its fraction-of-correct-reps against the graded quality score, "
        "so it measures how far the production heuristic is from a graded quality target.",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.md").write_text("\n".join(md) + "\n")
    print(results_table(results))


if __name__ == "__main__":
    main()

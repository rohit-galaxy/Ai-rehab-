"""Dropout-risk forecaster: rules -> logistic -> LightGBM -> GRU, isotonic calibration, TreeSHAP.

    PYTHONPATH=backend python -m ml.risk.train
Exports ml/artifacts/risk_model.txt (LightGBM) + risk_calibration.json for backend/app/ai/risk.py.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from torch import nn

from app.ai.risk import FEATURES, HORIZON_DAYS, Day, features, rule_score
from ml.config import params, path
from ml.risk.simulator import dropout_label, simulate_patient
from ml.tracking import run, write_metrics

SEQ = 14
DAY_DIM = 6


def day_vec(d: Day) -> list[float]:
    return [float(d.done), float(d.session), (d.form or 0) / 100, (d.pain_after if d.pain_after is not None else 0) / 10,
            float(d.pain_after is not None), 0.0]


def build(n_patients: int, n_days: int, rng: np.random.Generator):
    X, S, y, pid = [], [], [], []
    for p in range(n_patients):
        days, s0 = simulate_patient(rng, n_days)
        for t in range(SEQ, n_days - HORIZON_DAYS):
            label = dropout_label(days, t, HORIZON_DAYS)
            if label is None:
                continue
            X.append(features(days[: t + 1], s0 + t))
            seq = [day_vec(d) for d in days[t + 1 - SEQ:t + 1]]
            for row in seq:
                row[5] = (s0 + t) / 60
            S.append(seq)
            y.append(label)
            pid.append(p)
    return np.array(X, np.float32), np.array(S, np.float32), np.array(y), np.array(pid)


def ece(p, y, bins=10) -> float:
    edges, tot = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def metrics(p, y) -> dict:
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, np.clip(p, 0, 1))), "ece": ece(p, y), "prevalence": float(y.mean())}


class GRUNet(nn.Module):
    def __init__(self, h: int = 32):
        super().__init__()
        self.gru = nn.GRU(DAY_DIM, h, batch_first=True)
        self.out = nn.Linear(h, 1)

    def forward(self, x):
        return self.out(self.gru(x)[0][:, -1]).squeeze(-1)


def fit_gru(S, y, Sv, yv, epochs: int = 12) -> GRUNet:
    torch.manual_seed(0)
    net = GRUNet()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    X, Y = torch.tensor(S), torch.tensor(y, dtype=torch.float32)
    best, state = 1e9, None
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X)).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(nn.functional.binary_cross_entropy_with_logits(net(torch.tensor(Sv)), torch.tensor(yv, dtype=torch.float32)))
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval()


def main() -> None:
    p = params()
    n, days = p["risk"]["patients"], p["risk"]["days"]
    rng = np.random.default_rng(p["seed"])
    X, S, y, pid = build(n, days, rng)
    # Split by patient, never by day.
    order = np.random.default_rng(1).permutation(n)
    split = {int(i): ("test" if r < n * 0.2 else "val" if r < n * 0.35 else "train") for r, i in enumerate(order)}
    part = np.array([split[int(i)] for i in pid])
    tr, va, te = (part == s for s in ("train", "val", "test"))
    print(f"windows train={tr.sum()} val={va.sum()} test={te.sum()} prevalence={y.mean():.2f}")

    results: dict[str, dict] = {}
    with run("risk", "ladder", {"patients": n, "days": days}) as r:
        results["rules"] = metrics(np.array([rule_score(list(x)) for x in X[te]]), y[te])
        results["missed2_heuristic"] = metrics((X[te][:, FEATURES.index("missed_run")] >= 2).astype(float), y[te])
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)).fit(X[tr], y[tr])
        results["logistic"] = metrics(lr.predict_proba(X[te])[:, 1], y[te])
        gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
        raw_va, raw_te = gbm.predict_proba(X[va])[:, 1], gbm.predict_proba(X[te])[:, 1]
        results["lightgbm_raw"] = metrics(raw_te, y[te])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_va, y[va])
        results["lightgbm_calibrated"] = metrics(iso.predict(raw_te), y[te])
        net = fit_gru(S[tr], y[tr], S[va], y[va])
        with torch.no_grad():
            g_va = torch.sigmoid(net(torch.tensor(S[va]))).numpy()
            g_te = torch.sigmoid(net(torch.tensor(S[te]))).numpy()
        results["gru_raw"] = metrics(g_te, y[te])
        results["gru_calibrated"] = metrics(IsotonicRegression(out_of_bounds="clip").fit(g_va, y[va]).predict(g_te), y[te])
        r.log_metrics(results)

    out = path("ml/artifacts")
    gbm.booster_.save_model(str(out / "risk_model.txt"))
    xs = np.unique(raw_va)
    cal = {"x": [float(v) for v in xs], "y": [float(v) for v in iso.predict(xs)]}
    (out / "risk_calibration.json").write_text(json.dumps(cal))
    contrib = gbm.booster_.predict(X[te][:500], pred_contrib=True)[:, :-1]
    results["global_importance_mean_abs_shap"] = dict(sorted(zip(FEATURES, map(float, np.abs(contrib).mean(0))), key=lambda kv: -kv[1]))
    results["note"] = "Simulated patients only; see docs/model_cards/risk.md"
    write_metrics("risk", results)
    print(json.dumps({k: {m: round(v, 3) for m, v in d.items()} for k, d in results.items() if isinstance(d, dict) and "auc" in d}, indent=1))


if __name__ == "__main__":
    main()

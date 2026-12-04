"""Supervised multi-task training of the pose model, then temperature calibration and test evaluation.

    python -m ml.train.train_pose --backbone tcn
    python -m ml.train.train_pose --backbone stgcn --init ml/artifacts/pretrained_encoder.pt
    python -m ml.train.train_pose --label-fraction 0.1   # label-scarcity experiment
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch
import torch.nn.functional as F

from ml.config import params, path
from ml.data.build import load_split
from ml.eval.evaluate import evaluate
from ml.models.heads import PoseModel, multitask_loss
from ml.models.predictor import NNPredictor
from ml.schema import EXERCISES, FAULTS, FEATURE_VERSION, PHASES
from ml.tracking import run, write_metrics
from ml.train.common import device, loader, seed_everything, subsample_subjects


def _epoch(model, dl, dev, weights, opt=None, sched=None) -> dict:
    train = opt is not None
    model.train(train)
    sums, n = {}, 0
    with torch.set_grad_enabled(train):
        for batch in dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(batch["x"])
            loss, parts = multitask_loss(out, batch, weights)
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            bs = len(batch["x"])
            n += bs
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v * bs
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def fit_temperature(model: PoseModel, dl, dev) -> float:
    """Temperature scaling (Guo et al., 2017) of the exercise head on the validation split."""
    model.eval()
    logits, ys = [], []
    for batch in dl:
        logits.append(model(batch["x"].to(dev))["exercise"].cpu())
        ys.append(batch["exercise"])
    logits, ys = torch.cat(logits), torch.cat(ys)
    best_t, best_nll = 1.0, float("inf")
    for t in torch.linspace(0.5, 5.0, 46):
        nll = float(F.cross_entropy(logits / t, ys))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def _save(dest, model, win, metrics: dict, name: str, state: dict) -> None:
    torch.save({
        "feature_version": FEATURE_VERSION, "config": model.config, "state_dict": state,
        "window": win, "labels": {"exercises": EXERCISES, "phases": PHASES, "faults": FAULTS},
        "metrics": metrics, "name": name,
    }, dest)


def train(backbone: str, epochs: int, init: str | None = None, label_fraction: float = 1.0,
          max_windows: int | None = None, out: str | None = "ml/artifacts/pose_model.pt", tag: str | None = None) -> dict:
    p = params()
    seed_everything(p["seed"])
    dev = device(p["train"]["device"])
    m, tr, win = p["models"], p["train"], p["window"]
    model = PoseModel(backbone, m["hidden"], m["dropout"]).to(dev)
    if init:
        ckpt = torch.load(path(init), map_location="cpu", weights_only=True)
        if ckpt["backbone"] != backbone:
            raise ValueError(f"pretrained encoder is {ckpt['backbone']}, model is {backbone}")
        model.encoder.load_state_dict(ckpt["encoder"])

    train_clips = subsample_subjects(load_split("train"), label_fraction, p["seed"])
    dl_tr = loader(train_clips, win, tr["batch_size"], True, p["seed"], max_windows)
    dl_va = loader(load_split("val"), win, tr["batch_size"], False, p["seed"], max_windows and max_windows // 2)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tr["lr"], total_steps=max(1, epochs * len(dl_tr)))
    name = tag or f"{backbone}{'-pretrained' if init else ''}{f'-labels{label_fraction:g}' if label_fraction < 1 else ''}"

    best, best_state = float("inf"), None
    with run("pose-model", name, {"backbone": backbone, "init": init, "label_fraction": label_fraction, **tr, **m}) as r:
        for ep in range(epochs):
            t0 = time.time()
            tr_m = _epoch(model, dl_tr, dev, tr["loss_weights"], opt, sched)
            va_m = _epoch(model, dl_va, dev, tr["loss_weights"])
            r.log_metrics({"train": tr_m, "val": va_m}, step=ep)
            print(f"[{name}] epoch {ep + 1}/{epochs} train={tr_m['loss']:.3f} val={va_m['loss']:.3f} ({time.time() - t0:.0f}s)")
            if va_m["loss"] < best:
                best, best_state = va_m["loss"], copy.deepcopy(model.state_dict())
                if out:  # survive a killed session: the best weights so far are always on disk
                    _save(path(out + ".partial"), model, win, {}, name, best_state)
        model.load_state_dict(best_state)
        model.temperature.fill_(fit_temperature(model, dl_va, dev))
        model.cpu()
        test_metrics = evaluate(NNPredictor(model, win["length"], win["stride"], name=name), load_split("test"))
        test_metrics["n_params"] = sum(p_.numel() for p_ in model.parameters())
        test_metrics["temperature"] = float(model.temperature)
        r.log_metrics({"test": test_metrics})
        if out:
            _save(path(out), model, win, test_metrics, name, model.state_dict())
            path(out + ".partial").unlink(missing_ok=True)
            r.log_artifact(path(out))
    return test_metrics


def main() -> None:
    p = params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=p["models"]["backbone"])
    ap.add_argument("--epochs", type=int, default=p["train"]["epochs"])
    ap.add_argument("--init", default=None, help="pretrained encoder checkpoint")
    ap.add_argument("--label-fraction", type=float, default=1.0)
    ap.add_argument("--max-windows", type=int, default=None, help="cap windows per epoch for quick CPU runs")
    ap.add_argument("--out", default="ml/artifacts/pose_model.pt")
    a = ap.parse_args()
    metrics = train(a.backbone, a.epochs, a.init, a.label_fraction, a.max_windows, a.out)
    write_metrics("pose_model", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()

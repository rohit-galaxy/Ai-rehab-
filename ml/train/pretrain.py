"""Masked-joint self-supervised pretraining of the pose encoder.

Uses every training-split clip regardless of labels (and never the test split), so
unlabeled motion from any dataset still improves the encoder.

    python -m ml.train.pretrain --backbone tcn --epochs 15
"""

from __future__ import annotations

import argparse
import time

import torch

from ml.config import params, path
from ml.data.build import load_split
from ml.models.heads import MaskedPoseModel, mask_input
from ml.tracking import run
from ml.train.common import device, loader, seed_everything


def pretrain(backbone: str, epochs: int, out: str, max_windows: int | None = None) -> dict:
    p = params()
    seed_everything(p["seed"])
    dev = device(p["train"]["device"])
    m = p["models"]
    model = MaskedPoseModel(backbone, m["hidden"], m["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p["pretrain"]["lr"], weight_decay=p["train"]["weight_decay"])
    dl = loader(load_split("train"), p["window"], p["train"]["batch_size"], True, p["seed"], max_windows)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, p["pretrain"]["lr"], total_steps=max(1, epochs * len(dl)))
    gen = torch.Generator(device="cpu").manual_seed(p["seed"])
    history = []
    with run("pose-pretrain", f"{backbone}-mjm", {"backbone": backbone, "epochs": epochs, **p["pretrain"]}) as r:
        for ep in range(epochs):
            model.train()
            t0, total, n = time.time(), 0.0, 0
            for batch in dl:
                x = batch["x"]
                xm, mask = mask_input(x, p["pretrain"]["mask_ratio"], gen)
                x, xm, mask = x.to(dev), xm.to(dev), mask.to(dev)
                recon = model(xm)
                # Only reconstruct masked joints that were actually visible in the input.
                valid = mask & (x[..., 3] > 0.3)
                loss = ((recon - x[..., :3]) ** 2).sum(-1)[valid].mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += float(loss) * len(x)
                n += len(x)
            history.append(total / max(n, 1))
            r.log_metrics({"recon_mse": history[-1]}, step=ep)
            print(f"[pretrain {backbone}] epoch {ep + 1}/{epochs} recon_mse={history[-1]:.4f} ({time.time() - t0:.0f}s)")
    torch.save({"backbone": backbone, "config": {"backbone": backbone, "hidden": m["hidden"], "dropout": m["dropout"]},
                "encoder": model.encoder.state_dict(), "history": history}, path(out))
    return {"recon_mse": history[-1] if history else None}


def main() -> None:
    p = params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=p["models"]["backbone"])
    ap.add_argument("--epochs", type=int, default=p["pretrain"]["epochs"])
    ap.add_argument("--max-windows", type=int, default=None, help="cap windows per epoch for quick CPU runs")
    ap.add_argument("--out", default="ml/artifacts/pretrained_encoder.pt")
    a = ap.parse_args()
    pretrain(a.backbone, a.epochs, a.out, a.max_windows)


if __name__ == "__main__":
    main()

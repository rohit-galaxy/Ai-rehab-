"""Multi-task model: one encoder, heads for exercise, phase, quality score and faults."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ml.models.encoders import ENCODERS
from ml.schema import EXERCISES, FAULTS, N_BODY, PHASES


class PoseModel(nn.Module):
    def __init__(self, backbone: str = "tcn", hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.config = {"backbone": backbone, "hidden": hidden, "dropout": dropout}
        self.encoder = ENCODERS[backbone](hidden=hidden, dropout=dropout)
        self.phase = nn.Linear(hidden, len(PHASES))
        pooled = hidden * 2
        self.exercise = nn.Sequential(nn.Linear(pooled, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, len(EXERCISES)))
        self.score = nn.Sequential(nn.Linear(pooled, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.faults = nn.Sequential(nn.Linear(pooled, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, len(FAULTS)))
        # Temperature for calibrated exercise probabilities; fitted on the validation split.
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return {
            "phase": self.phase(h),
            "exercise": self.exercise(pooled),
            "score": self.score(pooled).squeeze(-1),
            "faults": self.faults(pooled),
        }


class InferenceWrapper(nn.Module):
    """Probabilities out, so the browser doesn't re-implement softmax/sigmoid/temperature."""

    def __init__(self, model: PoseModel):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        o = self.model(x)
        return (
            F.softmax(o["phase"], -1),
            F.softmax(o["exercise"] / self.model.temperature, -1),
            torch.sigmoid(o["score"]),
            torch.sigmoid(o["faults"]),
        )


class MaskedPoseModel(nn.Module):
    """Self-supervised pretraining: reconstruct masked joint coordinates from context."""

    def __init__(self, backbone: str = "tcn", hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.encoder = ENCODERS[backbone](hidden=hidden, dropout=dropout)
        self.decoder = nn.Linear(hidden, N_BODY * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, _ = x.shape
        return self.decoder(self.encoder(x)).reshape(b, t, j, 3)


def mask_input(x: torch.Tensor, ratio: float, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks random joints and short time spans. Returns (masked x, bool mask (B, T, J))."""
    b, t, j, _ = x.shape
    joint_mask = torch.rand(b, 1, j, generator=generator, device=x.device) < ratio * 0.5
    span = max(1, t // 8)
    starts = torch.randint(0, t - span + 1, (b,), generator=generator, device=x.device)
    tt = torch.arange(t, device=x.device)[None, :]
    time_mask = ((tt >= starts[:, None]) & (tt < starts[:, None] + span))[:, :, None]
    rand_mask = torch.rand(b, t, j, generator=generator, device=x.device) < ratio * 0.5
    mask = joint_mask.expand(b, t, j) | time_mask.expand(b, t, j) | rand_mask
    xm = x.clone()
    xm[mask] = 0.0
    return xm, mask


def multitask_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], w: dict[str, float]) -> tuple[torch.Tensor, dict]:
    parts = {"exercise": F.cross_entropy(out["exercise"], batch["exercise"])}
    phase_logits = out["phase"]
    parts["phase"] = F.cross_entropy(phase_logits.reshape(-1, phase_logits.shape[-1]), batch["phase"].reshape(-1), ignore_index=-1) \
        if (batch["phase"] >= 0).any() else phase_logits.sum() * 0
    active = batch["active"]
    m = active >= 0
    if m.any():
        p_active = 1 - F.softmax(phase_logits, -1)[..., 0]
        parts["active"] = F.binary_cross_entropy(p_active[m].clamp(1e-6, 1 - 1e-6), active[m])
    else:
        parts["active"] = phase_logits.sum() * 0
    s = batch["score"]
    sm = ~torch.isnan(s)
    parts["score"] = F.mse_loss(torch.sigmoid(out["score"][sm]), s[sm]) if sm.any() else out["score"].sum() * 0
    f = batch["faults"]
    fm = f >= 0
    # Faults are rare positives; upweight them so the head doesn't collapse to "always fine".
    pos_weight = torch.tensor(w.get("fault_pos_weight", 4.0), device=f.device)
    parts["faults"] = F.binary_cross_entropy_with_logits(out["faults"][fm], f[fm], pos_weight=pos_weight) \
        if fm.any() else out["faults"].sum() * 0
    total = sum(w.get(k, 1.0) * v for k, v in parts.items())
    parts["loss"] = total
    return total, {k: float(v.detach()) for k, v in parts.items()}

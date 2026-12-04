"""Clip-level inference for a trained PoseModel (eval harness, shadow-mode replays)."""

from __future__ import annotations

import numpy as np
import torch

from ml.data.dataset import features
from ml.eval.aggregate import spread, window_starts
from ml.eval.evaluate import ClipPrediction
from ml.eval.metrics import count_reps
from ml.models.heads import InferenceWrapper, PoseModel
from ml.schema import FEATURE_VERSION, Clip


class NNPredictor:
    def __init__(self, model: PoseModel, length: int = 64, stride: int = 16, name: str | None = None, batch: int = 128):
        self.net = InferenceWrapper(model.eval())
        self.length, self.stride, self.batch = length, stride, batch
        self.name = name or model.config["backbone"]
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, ckpt_path, **kw) -> "NNPredictor":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt.get("feature_version") != FEATURE_VERSION:
            raise ValueError(f"checkpoint feature_version {ckpt.get('feature_version')} != {FEATURE_VERSION}")
        model = PoseModel(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["window"]["length"], ckpt["window"]["stride"], **kw)

    @torch.no_grad()
    def predict(self, clip: Clip) -> ClipPrediction:
        starts = window_starts(clip.n_frames, self.length, self.stride)
        xs = np.stack([features(clip, a, self.length) for a in starts])
        outs = [[], [], [], []]
        for i in range(0, len(xs), self.batch):
            res = self.net(torch.from_numpy(xs[i:i + self.batch]).to(self.device))
            for k, v in enumerate(res):
                outs[k].append(v.cpu().numpy())
        phase_w, ex_w, score_w, fault_w = (np.concatenate(o) for o in outs)
        n = min(clip.n_frames, self.length)
        phase = spread(phase_w[:, :n], starts, self.length, clip.n_frames)
        # Score is only meaningful where the patient is mid-rep; weight windows by how active they are.
        w = 1 - phase_w[..., 0].mean(1) + 1e-3
        return ClipPrediction(
            phase_probs=phase,
            fault_probs=spread(fault_w, starts, self.length, clip.n_frames),
            window_exercise_probs=ex_w,
            clip_score=float(np.average(score_w, weights=w)),
            rep_count=count_reps(phase),
        )

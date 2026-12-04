"""LightGBM baseline on hand-crafted features: second rung of the ladder."""

from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np

from ml.data.dataset import features, window_labels
from ml.eval.aggregate import spread, window_starts
from ml.eval.evaluate import ClipPrediction
from ml.eval.metrics import count_reps
from ml.features import clip_frame_features, window_features
from ml.schema import EXERCISE_INDEX, EXERCISES, FAULTS, PHASES, Clip

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1)


def _windows(clips: list[Clip], length: int, stride: int, min_fault_frames: int):
    xs, ex, score, faults = [], [], [], []
    for c in clips:
        for a in window_starts(c.n_frames, length, stride):
            xs.append(window_features(features(c, a, length)))
            y = window_labels(c, a, length, min_fault_frames)
            ex.append(EXERCISE_INDEX[c.exercise_id])
            score.append(y["score"])
            faults.append(y["faults"])
    return np.array(xs), np.array(ex), np.array(score, np.float32), np.array(faults)


def _frames(clips: list[Clip], every: int = 3):
    xs, ys = [], []
    for c in clips:
        known = np.where(c.phase >= 0)[0][::every]
        if len(known):
            xs.append(clip_frame_features(c)[known])
            ys.append(c.phase[known])
    return np.concatenate(xs), np.concatenate(ys)


class LGBMPredictor:
    name = "lightgbm"

    def __init__(self, length: int = 64, stride: int = 16, min_fault_frames: int = 4):
        self.length, self.stride, self.min_fault_frames = length, stride, min_fault_frames
        self.exercise = self.phase = self.score = None
        self.faults: dict[int, lgb.LGBMClassifier] = {}

    def fit(self, train: list[Clip], val: list[Clip]) -> "LGBMPredictor":
        x, ex, score, faults = _windows(train, self.length, self.stride * 2, self.min_fault_frames)
        xv, exv, _, _ = _windows(val, self.length, self.stride * 2, self.min_fault_frames)
        stop = [lgb.early_stopping(30, verbose=False)]
        self.exercise = lgb.LGBMClassifier(**PARAMS).fit(x, ex, eval_set=[(xv, exv)], callbacks=stop)
        m = ~np.isnan(score)
        if m.sum() > 20:
            self.score = lgb.LGBMRegressor(**PARAMS).fit(x[m], score[m])
        for i in range(len(FAULTS)):
            y = faults[:, i]
            k = y >= 0
            if k.sum() > 20 and 0 < y[k].sum() < k.sum():
                self.faults[i] = lgb.LGBMClassifier(**PARAMS).fit(x[k], y[k].astype(int))
        fx, fy = _frames(train)
        if len(np.unique(fy)) > 1:
            self.phase = lgb.LGBMClassifier(**PARAMS).fit(fx, fy)
        return self

    def predict(self, clip: Clip) -> ClipPrediction:
        starts = window_starts(clip.n_frames, self.length, self.stride)
        x = np.array([window_features(features(clip, a, self.length)) for a in starts])
        ex = np.zeros((len(x), len(EXERCISES)))
        ex[:, self.exercise.classes_] = self.exercise.predict_proba(x)
        fault_w = np.zeros((len(x), len(FAULTS)))
        for i, m in self.faults.items():
            fault_w[:, i] = m.predict_proba(x)[:, 1]
        phase = None
        if self.phase is not None:
            phase = np.zeros((clip.n_frames, len(PHASES)))
            phase[:, self.phase.classes_] = self.phase.predict_proba(clip_frame_features(clip))
        clip_score = None
        if self.score is not None:
            s = self.score.predict(x)
            if phase is not None:
                w = np.array([1 - phase[a:a + self.length, 0].mean() for a in starts]) + 1e-3
                clip_score = float(np.clip(np.average(s, weights=w), 0, 1))
            else:
                clip_score = float(np.clip(s.mean(), 0, 1))
        return ClipPrediction(
            phase_probs=phase,
            fault_probs=spread(fault_w, starts, self.length, clip.n_frames),
            window_exercise_probs=ex,
            clip_score=clip_score,
            rep_count=count_reps(phase) if phase is not None else None,
        )

    def save(self, path) -> None:
        joblib.dump(self, path)

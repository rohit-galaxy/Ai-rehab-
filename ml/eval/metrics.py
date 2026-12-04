from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    labels = np.unique(y_true)
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.sum() == 0 and y_pred.sum() == 0:
        return float("nan")
    return float(f1_score(y_true, y_pred, zero_division=0))


def ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    if len(probs) == 0:
        return float("nan")
    conf = probs.max(1)
    correct = probs.argmax(1) == y_true
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b)))) if len(a) else float("nan")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of consecutive True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def count_reps(phase_probs: np.ndarray, fps: float = 30.0, require_hold: bool = True,
               on: float = 0.6, off: float = 0.4, min_s: float = 0.6, min_hold_frames: int = 5) -> int:
    """Rep segments from per-frame phase probabilities with hysteresis on P(not rest).

    `require_hold` counts only reps that reached the hold phase, matching the engine,
    which treats an un-held movement as a partial rep.
    """
    k = 5
    active = np.convolve(1 - phase_probs[:, 0], np.ones(k) / k, mode="same")
    state, start, n = False, 0, 0
    for t, a in enumerate(np.append(active, 0.0)):
        if not state and a > on:
            state, start = True, t
        elif state and a < off:
            state = False
            if t - start >= min_s * fps:
                held = (phase_probs[start:t].argmax(1) == 2).sum() >= min_hold_frames
                n += int(held or not require_hold)
    return n


def auc(y_true, scores) -> float:
    """Rank-based ROC AUC (Mann-Whitney U); nan if only one class is present."""
    import numpy as np
    from scipy.stats import rankdata

    y, sc = np.asarray(y_true).astype(int), np.asarray(scores, float)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(sc)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

"""One evaluation protocol for every model on the frozen test split.

Each model implements `Predictor.predict(clip) -> ClipPrediction`; this module turns
those into frame-, window- and clip-level metrics, plus breakdowns by camera view,
body side and dataset.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ml.eval.metrics import auc, binary_f1, ece, mae, macro_f1, runs, spearman
from ml.schema import EXERCISE_INDEX, FAULTS, Clip


@dataclass
class ClipPrediction:
    phase_probs: np.ndarray | None = None  # (T, 4)
    fault_probs: np.ndarray | None = None  # (T, F)
    window_exercise_probs: np.ndarray | None = None  # (W, C)
    clip_score: float | None = None
    rep_count: int | None = None


class Predictor(Protocol):
    name: str

    def predict(self, clip: Clip) -> ClipPrediction: ...


def gt_rep_count(clip: Clip) -> int | None:
    if "reps" in clip.meta:
        return sum(1 for r in clip.meta["reps"] if "incomplete_rom" not in r["faults"])
    if (clip.active == -1).all():
        return None
    return len(runs(clip.active == 1))


def gt_clip_score(clip: Clip) -> float | None:
    s = clip.score[~np.isnan(clip.score)]
    return float(s.mean()) if len(s) else None


def _evaluate_core(predictor: Predictor, clips: list[Clip]) -> dict:
    acc = defaultdict(list)
    groups: dict[str, list[int]] = defaultdict(list)
    per_clip = []
    for i, clip in enumerate(clips):
        pred = predictor.predict(clip)
        rec: dict = {}
        if pred.window_exercise_probs is not None:
            y = EXERCISE_INDEX[clip.exercise_id]
            acc["ex_probs"].append(pred.window_exercise_probs)
            acc["ex_true"].append(np.full(len(pred.window_exercise_probs), y))
            rec["ex_correct"] = float((pred.window_exercise_probs.argmax(1) == y).mean())
        if pred.phase_probs is not None:
            known = clip.phase >= 0
            acc["phase_true"].append(clip.phase[known])
            acc["phase_pred"].append(pred.phase_probs[known].argmax(1))
            ak = clip.active >= 0
            acc["active_true"].append(clip.active[ak])
            acc["active_pred"].append((pred.phase_probs[ak, 0] < 0.5).astype(int))
        if pred.fault_probs is not None and clip.faults_known:
            bits = ((clip.faults[:, None] >> np.arange(len(FAULTS))) & 1).astype(int)
            acc["fault_true"].append(bits)
            acc["fault_pred"].append((pred.fault_probs >= 0.5).astype(int))
            rec["fault_true"], rec["fault_pred"] = bits, (pred.fault_probs >= 0.5).astype(int)
        gt_n = gt_rep_count(clip)
        if pred.rep_count is not None and gt_n is not None:
            rec["rep_err"] = abs(pred.rep_count - gt_n)
            acc["rep_err"].append(rec["rep_err"])
        gt_s = gt_clip_score(clip)
        if pred.clip_score is not None and gt_s is not None:
            acc["score_true"].append(gt_s)
            acc["score_pred"].append(pred.clip_score)
            rec["score_err"] = abs(pred.clip_score - gt_s)
        per_clip.append(rec)
        for key in (f"view:{clip.view}", f"side:{clip.side}", f"dataset:{clip.dataset}"):
            groups[key].append(i)

    out: dict = {"n_clips": len(clips)}
    if acc["ex_probs"]:
        probs, y = np.concatenate(acc["ex_probs"]), np.concatenate(acc["ex_true"])
        out["exercise_macro_f1"] = macro_f1(y, probs.argmax(1))
        out["exercise_acc"] = float((probs.argmax(1) == y).mean())
        out["exercise_ece"] = ece(probs, y)
    if acc["phase_true"]:
        out["phase_macro_f1"] = macro_f1(np.concatenate(acc["phase_true"]), np.concatenate(acc["phase_pred"]))
        out["active_f1"] = binary_f1(np.concatenate(acc["active_true"]), np.concatenate(acc["active_pred"]))
    if acc["fault_true"]:
        out |= _fault_metrics(np.concatenate(acc["fault_true"]), np.concatenate(acc["fault_pred"]))
    if acc["rep_err"]:
        out["rep_count_mae"] = float(np.mean(acc["rep_err"]))
        out["rep_count_exact"] = float(np.mean(np.array(acc["rep_err"]) == 0))
    if acc["score_true"]:
        out["score_mae"] = mae(acc["score_true"], acc["score_pred"])
        out["score_spearman"] = spearman(np.array(acc["score_true"]), np.array(acc["score_pred"]))
        # Binary-labelled datasets (UI-PRMD, REHAB24-6): can the score separate mostly-correct from mostly-incorrect clips?
        out["correct_auc"] = auc(np.array(acc["score_true"]) > 0.5, acc["score_pred"])

    out["breakdown"] = {}
    for key, idx in sorted(groups.items()):
        g: dict = {"n": len(idx)}
        recs = [per_clip[i] for i in idx]
        ex = [r["ex_correct"] for r in recs if "ex_correct" in r]
        if ex:
            g["exercise_acc"] = float(np.mean(ex))
        rep = [r["rep_err"] for r in recs if "rep_err" in r]
        if rep:
            g["rep_count_mae"] = float(np.mean(rep))
        ft = [r for r in recs if "fault_true" in r]
        if ft:
            g["fault_macro_f1"] = _fault_metrics(np.concatenate([r["fault_true"] for r in ft]),
                                                 np.concatenate([r["fault_pred"] for r in ft]))["fault_macro_f1"]
        sc = [r["score_err"] for r in recs if "score_err" in r]
        if sc:
            g["score_mae"] = float(np.mean(sc))
        out["breakdown"][key] = g
    return out


def _fault_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    per = {f: binary_f1(y[:, i], p[:, i]) for i, f in enumerate(FAULTS) if y[:, i].sum() > 0}
    vals = [v for v in per.values() if v == v]
    return {"fault_macro_f1": float(np.mean(vals)) if vals else float("nan"), "fault_f1": per}


class _Cached:
    def __init__(self, inner: Predictor):
        self.inner, self.name, self._c = inner, inner.name, {}

    def predict(self, clip: Clip) -> ClipPrediction:
        if clip.clip_id not in self._c:
            self._c[clip.clip_id] = self.inner.predict(clip)
        return self._c[clip.clip_id]


def evaluate(predictor: Predictor, clips: list[Clip], headline: str | None = None) -> dict:
    """Headline metrics use only the `eval.headline_dataset` clips (real data); every dataset,
    synthetic included, is also reported separately under `by_dataset`."""
    from ml.config import params

    headline = headline or params().get("eval", {}).get("headline_dataset")
    cp = _Cached(predictor)
    names = sorted({c.dataset for c in clips})
    by = {d: _evaluate_core(cp, [c for c in clips if c.dataset == d]) for d in names}
    if headline and headline in by:
        out = dict(by[headline])
        out["headline_dataset"] = headline
    else:
        out = _evaluate_core(cp, clips)
        out["headline_dataset"] = "all"
    out["by_dataset"] = {d: {k: v for k, v in m.items() if k not in ("breakdown", "fault_f1")} for d, m in by.items()}
    return out

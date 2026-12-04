"""Assemble pose_v2 from all enabled sources and freeze subject-level splits.

    python -m ml.data.build            # uses ml/params.yaml
    python -m ml.data.build --refreeze # reassign every subject (invalidates past test results)

Splits are frozen: a subject keeps its split across rebuilds, and only new subjects
are assigned. That keeps the test set comparable as datasets are added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from ml.config import params, path
from ml.data.converters import convert
from ml.data.store import read_clips, write_clips
from ml.data.synthetic import generate_dataset
from ml.schema import FEATURE_VERSION, Clip


def assign_splits(clips: list[Clip], fractions: dict[str, float], seed: int, existing: dict[str, str]) -> dict[str, str]:
    """subject_id -> train|val|test, stratified per dataset so every source is in every split."""
    out = dict(existing)
    by_ds: dict[str, list[str]] = defaultdict(list)
    for c in clips:
        if c.subject_id not in out and c.subject_id not in by_ds[c.dataset]:
            by_ds[c.dataset].append(c.subject_id)
    rng = np.random.default_rng(seed)
    for ds, subjects in sorted(by_ds.items()):
        subjects = sorted(subjects)
        rng.shuffle(subjects)
        n = len(subjects)
        n_test = max(1, round(n * fractions["test"])) if n >= 3 else 0
        n_val = max(1, round(n * fractions["val"])) if n >= 3 else 0
        for i, s in enumerate(subjects):
            out[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def split_hash(splits: dict[str, str]) -> str:
    test = sorted(s for s, v in splits.items() if v == "test")
    return hashlib.sha256(json.dumps(test).encode()).hexdigest()[:12]


def build(refreeze: bool = False) -> dict:
    p = params()
    d = p["data"]
    clips: list[Clip] = []
    if d["synthetic"]["enabled"]:
        clips += generate_dataset(d["synthetic"]["subjects"], d["synthetic"]["clips_per_exercise"], p["seed"])
    for name, cfg in d["sources"].items():
        if cfg.get("enabled"):
            got = convert(name, path(cfg["root"]), cfg)
            print(f"{name}: {len(got)} clips")
            clips += got
    if not clips:
        raise SystemExit("no clips: enable synthetic data or a source in ml/params.yaml")

    splits_path = path(d["splits"])
    existing = {}
    if splits_path.exists() and not refreeze:
        existing = json.loads(splits_path.read_text())["subjects"]
    subjects = assign_splits(clips, d["split_fractions"], p["seed"], existing)

    write_clips(clips, path(d["processed"]))
    summary = {
        "feature_version": FEATURE_VERSION,
        "test_hash": split_hash(subjects),
        "subjects": subjects,
        "counts": {
            split: dict(Counter(c.dataset for c in clips if subjects[c.subject_id] == split))
            for split in ("train", "val", "test")
        },
    }
    splits_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def load_split(split: str, datasets: set[str] | None = None) -> list[Clip]:
    d = params()["data"]
    subjects = json.loads(path(d["splits"]).read_text())["subjects"]
    return [c for c in read_clips(path(d["processed"]), datasets) if subjects.get(c.subject_id) == split]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true")
    s = build(ap.parse_args().refreeze)
    print(json.dumps({"test_hash": s["test_hash"], "counts": s["counts"]}, indent=2))


if __name__ == "__main__":
    main()

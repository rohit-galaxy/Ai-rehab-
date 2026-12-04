"""Parquet storage for pose_v2 clips: one row per clip, arrays stored as raw little-endian bytes."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ml.schema import FEATURE_VERSION, N_CHANNELS, N_LANDMARKS, Clip

SCHEMA = pa.schema([
    ("clip_id", pa.string()), ("dataset", pa.string()), ("subject_id", pa.string()),
    ("exercise_id", pa.string()), ("side", pa.string()), ("view", pa.string()),
    ("aspect", pa.float32()), ("fps", pa.float32()), ("n_frames", pa.int32()),
    ("landmarks", pa.binary()), ("phase", pa.binary()), ("active", pa.binary()),
    ("faults", pa.binary()), ("faults_known", pa.bool_()), ("score", pa.binary()),
    ("meta", pa.string()),
])


def write_clips(clips: Iterable[Clip], path: str | Path) -> None:
    rows = {name: [] for name in SCHEMA.names}
    for c in clips:
        c.validate()
        rows["clip_id"].append(c.clip_id)
        rows["dataset"].append(c.dataset)
        rows["subject_id"].append(c.subject_id)
        rows["exercise_id"].append(c.exercise_id)
        rows["side"].append(c.side)
        rows["view"].append(c.view)
        rows["aspect"].append(c.aspect)
        rows["fps"].append(c.fps)
        rows["n_frames"].append(c.n_frames)
        rows["landmarks"].append(c.landmarks.astype("<f4").tobytes())
        rows["phase"].append(c.phase.astype("<i1").tobytes())
        rows["active"].append(c.active.astype("<i1").tobytes())
        rows["faults"].append(c.faults.astype("<i4").tobytes())
        rows["faults_known"].append(c.faults_known)
        rows["score"].append(c.score.astype("<f4").tobytes())
        rows["meta"].append(json.dumps(c.meta, default=float))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(rows, schema=SCHEMA).replace_schema_metadata({"feature_version": FEATURE_VERSION})
    pq.write_table(table, path, compression="zstd")


def read_clips(path: str | Path, datasets: set[str] | None = None) -> list[Clip]:
    table = pq.read_table(path)
    version = (table.schema.metadata or {}).get(b"feature_version", b"").decode()
    if version != FEATURE_VERSION:
        raise ValueError(f"{path} has feature_version {version!r}, expected {FEATURE_VERSION!r}")
    clips: list[Clip] = []
    for r in table.to_pylist():
        if datasets and r["dataset"] not in datasets:
            continue
        t = r["n_frames"]
        clips.append(Clip(
            clip_id=r["clip_id"], dataset=r["dataset"], subject_id=r["subject_id"], exercise_id=r["exercise_id"],
            landmarks=np.frombuffer(r["landmarks"], "<f4").reshape(t, N_LANDMARKS, N_CHANNELS).copy(),
            side=r["side"], view=r["view"], aspect=float(r["aspect"]), fps=float(r["fps"]),
            phase=np.frombuffer(r["phase"], "<i1").copy(), active=np.frombuffer(r["active"], "<i1").copy(),
            faults=np.frombuffer(r["faults"], "<i4").copy(), faults_known=bool(r["faults_known"]),
            score=np.frombuffer(r["score"], "<f4").copy(), meta=json.loads(r["meta"]),
        ))
    return clips

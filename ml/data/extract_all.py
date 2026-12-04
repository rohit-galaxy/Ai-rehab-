"""Pre-extract MediaPipe landmarks for every video in parallel; converters then hit the cache.

    python -m ml.data.extract_all ml/data/raw/rehab24_6/videos --workers 4
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import get_context
from pathlib import Path


def _one(args: tuple[str, str]) -> str:
    from ml.data.extract_pose import extract_cached

    video, cache = args
    t0 = time.time()
    try:
        extract_cached(video, cache)
        return f"ok   {Path(video).name} {time.time() - t0:.0f}s"
    except Exception as e:  # keep going; the converter reports missing clips
        return f"FAIL {Path(video).name}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos")
    ap.add_argument("--cache", default=None, help="default: <videos>/../mediapipe_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--match", default="", help="only videos whose name contains this, e.g. Camera17")
    a = ap.parse_args()
    root = Path(a.videos)
    cache = Path(a.cache) if a.cache else root.parent / "mediapipe_cache"
    vids = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov") and a.match in p.name)
    todo = [(str(v), str(cache)) for v in vids if not (cache / f"{v.stem}.full.npz").exists()]
    print(f"{len(vids)} videos, {len(todo)} to extract with {a.workers} workers", flush=True)
    with get_context("spawn").Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(_one, todo), 1):
            print(f"[{i}/{len(todo)}] {msg}", flush=True)


if __name__ == "__main__":
    main()

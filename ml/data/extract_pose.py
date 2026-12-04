"""Run MediaPipe PoseLandmarker over a video file -> (T, 33, 4) landmarks.

Uses the same `.task` model the browser loads (see frontend/src/pose/poseService.ts), so
training data and live inference share one pose estimator. Requires the optional
`mediapipe` and `opencv-python-headless` packages (ml/requirements-video.txt).
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
CACHE = Path(__file__).resolve().parent / "cache"


def model_path(variant: str = "full") -> Path:
    path = CACHE / f"pose_landmarker_{variant}.task"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL.format(v=variant), path)
    return path


def fill_gaps(lms: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames with no detection (NaN); their visibility stays 0."""
    out = lms.copy()
    missing = np.isnan(out[:, 0, 0])
    if missing.all():
        return np.nan_to_num(out)
    idx = np.arange(len(out))
    for j in range(out.shape[1]):
        for c in range(3):
            out[missing, j, c] = np.interp(idx[missing], idx[~missing], out[~missing, j, c])
    out[missing, :, 3] = 0.0
    return out


def extract(video: str | Path, variant: str = "full", max_frames: int | None = None) -> tuple[np.ndarray, float, float]:
    """Returns (landmarks (T,33,4), fps, aspect)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path(variant))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    frames: list[np.ndarray] = []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while max_frames is None or i < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.pose_landmarks:
                frames.append(np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]], np.float32))
            else:
                frames.append(np.full((33, 4), np.nan, np.float32))
            i += 1
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {video}")
    return fill_gaps(np.stack(frames)), float(fps), float(w / h) if h else 16 / 9


def extract_cached(video: str | Path, cache_dir: str | Path, variant: str = "full") -> tuple[np.ndarray, float, float]:
    """MediaPipe is the slow step; cache per video so converters can be re-run cheaply."""
    video = Path(video)
    out = Path(cache_dir) / f"{video.stem}.{variant}.npz"
    if out.exists():
        z = np.load(out)
        return z["landmarks"], float(z["fps"]), float(z["aspect"])
    lms, fps, aspect = extract(video, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, landmarks=lms, fps=fps, aspect=aspect)
    return lms, fps, aspect


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    args = ap.parse_args()
    lms, fps, aspect = extract(args.video, args.variant)
    print(f"{lms.shape[0]} frames @ {fps:.1f} fps, aspect {aspect:.2f}, mean visibility {lms[..., 3].mean():.2f}")


if __name__ == "__main__":
    main()

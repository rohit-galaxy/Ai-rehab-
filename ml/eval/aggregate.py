from __future__ import annotations

import numpy as np


def window_starts(n_frames: int, length: int, stride: int) -> list[int]:
    last = max(0, n_frames - length)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def spread(values: np.ndarray, starts: list[int], length: int, n_frames: int) -> np.ndarray:
    """Average window-level (W, K) or per-frame (W, L, K) predictions back onto (T, K) frames."""
    k = values.shape[-1]
    acc = np.zeros((n_frames, k))
    cnt = np.zeros((n_frames, 1))
    for w, a in enumerate(starts):
        b = min(a + length, n_frames)
        v = values[w] if values.ndim == 2 else values[w, : b - a]
        acc[a:b] += v
        cnt[a:b] += 1
    return acc / np.maximum(cnt, 1)

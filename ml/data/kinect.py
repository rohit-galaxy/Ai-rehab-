"""Map Kinect v2 skeletons onto the 33 MediaPipe landmarks via orthographic projection.

Kinect-only datasets (UI-PRMD, KIMORE without RGB) carry a domain gap: perfect
visibility and no MediaPipe jitter. Clips converted here get `meta.source = "kinect"`
so evaluation can report them separately.
"""

from __future__ import annotations

import numpy as np

# Kinect v2 SDK JointType order.
KINECT_V2 = [
    "SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft",
    "HandTipRight", "ThumbRight",
]

TO_MEDIAPIPE = {
    0: "Head", 11: "ShoulderLeft", 12: "ShoulderRight", 13: "ElbowLeft", 14: "ElbowRight",
    15: "WristLeft", 16: "WristRight", 17: "HandLeft", 18: "HandRight", 19: "HandLeft", 20: "HandRight",
    21: "HandLeft", 22: "HandRight", 23: "HipLeft", 24: "HipRight", 25: "KneeLeft", 26: "KneeRight",
    27: "AnkleLeft", 28: "AnkleRight", 31: "FootLeft", 32: "FootRight",
}


def kinect_to_mediapipe(joints: np.ndarray, names: list[str] = KINECT_V2, view: str = "front",
                        scale: float = 0.35) -> np.ndarray:
    """joints: (T, J, 3) camera space in metres (X to the sensor's left, Y up, Z away).

    Returns (T, 33, 4) in image-normalised coords for a square frame.
    """
    t = joints.shape[0]
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros((t, 33, 4), np.float32)
    if view == "front":
        u, v = -joints[..., 0], -joints[..., 1]
        depth = joints[..., 2]
    else:  # side: depth axis becomes image x
        u, v = -joints[..., 2], -joints[..., 1]
        depth = joints[..., 0]
    center_u = np.median(u[:, idx["SpineBase"]])
    center_v = np.median(v[:, idx["SpineBase"]])
    for lm, name in TO_MEDIAPIPE.items():
        j = idx[name]
        out[:, lm, 0] = 0.5 + (u[:, j] - center_u) * scale
        out[:, lm, 1] = 0.5 + (v[:, j] - center_v) * scale
        out[:, lm, 2] = depth[:, j] - np.median(depth[:, idx["SpineBase"]])
    # Kinect has no heel or face points: heel sits just behind/below the ankle, face around the head.
    for heel, ankle in ((29, 27), (30, 28)):
        out[:, heel, :3] = out[:, ankle, :3] + np.array([0.0, 0.015, 0.0])
    for i in range(1, 11):
        out[:, i, :3] = out[:, 0, :3] + np.array([(i - 5.5) * 0.004, -0.01 if i < 9 else 0.015, 0.0])
    out[..., 3] = 1.0
    return out

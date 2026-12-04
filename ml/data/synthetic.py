"""Kinematic synthetic generator for pose_v2.

A 2D stick figure is animated with forward kinematics for each app exercise, with
subject-level traits (proportions, speed, ROM limit, fault propensity) and the
failure modes MediaPipe shows in practice: jitter, camera tilt, far-side occlusion
and left/right swaps. Labels come from the clean geometry, before any corruption,
so the rules engine (which sees the corrupted landmarks) is not graded against itself.

Used for augmentation, pretraining and unit-test fixtures; never as the headline test set.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from ml.data.normalize import angle_at, mirror
from ml.exercises import SPECS
from ml.schema import APP_EXERCISES, FPS, PHASE_INDEX, Clip, faults_to_mask

NEAR = "l"
FAR = "r"

FAULTS_BY_EXERCISE = {
    "straight_leg_raise": ["knee_bent"],
    "heel_slides": ["heel_lifted"],
    "mini_squat": ["trunk_lean", "too_deep"],
    "shoulder_flexion": ["elbow_bent", "trunk_lean"],
    "shoulder_abduction": ["elbow_bent", "trunk_lean"],
    "hip_abduction": ["knee_bent", "trunk_lean"],
    "glute_bridge": ["feet_too_far"],
    "bird_dog": ["knee_bent", "arm_not_raised"],
}


@dataclass
class Subject:
    id: str
    height: float
    speed: float
    rom_limit: float  # fraction of target the subject can reach on a good day
    fault_rate: float
    noise: float
    tilt_deg: float

    @property
    def seg(self) -> dict[str, float]:
        h = self.height
        return {"torso": 0.30 * h, "thigh": 0.245 * h, "shank": 0.246 * h, "uarm": 0.186 * h,
                "farm": 0.146 * h, "foot": 0.08 * h, "head": 0.12 * h, "sw": 0.22 * h, "hw": 0.16 * h}


def make_subject(i: int, rng: np.random.Generator) -> Subject:
    return Subject(
        id=f"syn{i:03d}",
        height=float(rng.uniform(0.9, 1.1)),
        speed=float(rng.uniform(0.7, 1.4)),
        rom_limit=float(rng.uniform(0.75, 1.15)),
        fault_rate=float(rng.beta(2, 5)),
        noise=float(rng.uniform(0.002, 0.008)),
        tilt_deg=float(rng.normal(0, 4)),
    )


def d(theta: np.ndarray | float) -> np.ndarray:
    """Unit vector at `theta` degrees from straight down, positive towards +x (image y points down)."""
    t = np.radians(np.asarray(theta, dtype=np.float64))
    return np.stack([np.sin(t), np.cos(t)], axis=-1)


def _lerp(a, b, p):
    return a + (b - a) * p


def _two_link_ik(root: np.ndarray, end: np.ndarray, l1: float, l2: float, bend_up: bool) -> np.ndarray:
    """Middle joint of a two-link chain; `bend_up` puts it on the -y side of root->end."""
    v = end - root
    dist = np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6, l1 + l2 - 1e-6)
    u = v / dist
    cos_a = np.clip((l1**2 + dist**2 - l2**2) / (2 * l1 * dist), -1, 1)
    sin_a = np.sqrt(1 - cos_a**2)
    perp = np.stack([u[..., 1], -u[..., 0]], -1)  # rotate u by -90 deg (points to -y for +x u)
    if not bend_up:
        perp = -perp
    return root + l1 * (cos_a * u + sin_a * perp)


def _leg(hip, thigh_t, shank_t, s, foot_forward=1.0):
    knee = hip + s["thigh"] * d(thigh_t)
    ankle = knee + s["shank"] * d(shank_t)
    foot_dir = d(np.asarray(shank_t) - 90 * foot_forward)
    return knee, ankle, ankle - 0.25 * s["foot"] * foot_dir, ankle + s["foot"] * foot_dir


def _arm(shoulder, uarm_t, farm_t, s):
    elbow = shoulder + s["uarm"] * d(uarm_t)
    return elbow, elbow + s["farm"] * d(farm_t)


def _side_view(n_frames, s, torso_t, hip, legs, arms, nose_dir):
    """Assemble joints for a side view. legs/arms: {"l": (thigh_t, shank_t), ...}."""
    shoulder = hip + s["torso"] * d(torso_t)
    j = {"hip_l": hip, "hip_r": hip.copy(), "shoulder_l": shoulder, "shoulder_r": shoulder.copy()}
    for k, (tt, st) in legs.items():
        j[f"knee_{k}"], j[f"ankle_{k}"], j[f"heel_{k}"], j[f"foot_{k}"] = _leg(j[f"hip_{k}"], tt, st, s)
    for k, (ut, ft) in arms.items():
        j[f"elbow_{k}"], j[f"wrist_{k}"] = _arm(j[f"shoulder_{k}"], ut, ft, s)
    j["nose"] = shoulder + s["head"] * d(nose_dir)
    return j


def pose_for(ex: str, p: np.ndarray, sev: dict[str, np.ndarray], s: dict[str, float], extra: dict) -> dict[str, np.ndarray]:
    """Joint positions (T, 2) in body coordinates, canonical: left side near / moving, facing +x."""
    t = len(p)
    spec = SPECS[ex]
    ang = spec.start + (spec.target - spec.start) * p
    z = np.zeros((t, 2))
    zf = np.zeros(t)
    f = lambda name: sev.get(name, zf)  # noqa: E731

    if ex == "straight_leg_raise":
        elev = 180 - ang
        thigh = 90 + elev
        shank = thigh - (4 + 32 * f("knee_bent"))
        return _side_view(t, s, -90 + zf, z,
                          {"l": (thigh, shank), "r": (135 + zf, 45 + zf)},
                          {"l": (90 + zf, 90 + zf), "r": (90 + zf, 90 + zf)}, -100 + zf)

    if ex == "heel_slides":
        kappa = np.radians(ang)
        l1, l2 = s["thigh"], s["shank"]
        dist = np.sqrt(l1**2 + l2**2 - 2 * l1 * l2 * np.cos(kappa))
        lift = 0.12 * f("heel_lifted")
        ankle = np.stack([np.sqrt(np.maximum(dist**2 - lift**2, 1e-6)), -lift], -1)
        knee = _two_link_ik(z, ankle, l1, l2, bend_up=True)
        j = _side_view(t, s, -90 + zf, z, {"r": (90 + zf, 90 + zf)},
                       {"l": (90 + zf, 90 + zf), "r": (90 + zf, 90 + zf)}, -100 + zf)
        j["knee_l"], j["ankle_l"] = knee, ankle
        fd = np.array([1.0, 0.0])
        j["heel_l"], j["foot_l"] = ankle - 0.25 * s["foot"] * fd, ankle + s["foot"] * d(180 + zf)
        return j

    if ex == "mini_squat":
        phi = 180 - ang
        beta = phi * 0.5
        ankle = z
        knee = ankle + s["shank"] * np.stack([np.sin(np.radians(beta)), -np.cos(np.radians(beta))], -1)
        hip = knee + s["thigh"] * np.stack([-np.sin(np.radians(phi - beta)), -np.cos(np.radians(phi - beta))], -1)
        tau = 6 + 0.4 * phi + 32 * f("trunk_lean")
        j = _side_view(t, s, 180 - tau, hip, {}, {"l": (40 + zf, 75 + zf), "r": (40 + zf, 75 + zf)}, 170 - tau)
        for k in ("l", "r"):
            j[f"knee_{k}"], j[f"ankle_{k}"] = knee.copy(), ankle.copy()
            j[f"heel_{k}"] = ankle - np.array([0.25 * s["foot"], 0.0])
            j[f"foot_{k}"] = ankle + np.array([s["foot"], 0.0])
        return j

    if ex == "shoulder_flexion":
        lean = -(4 + 18 * f("trunk_lean"))  # leaning back
        torso_t = 180 + lean
        uarm = ang - lean
        farm = uarm + 55 * f("elbow_bent")
        return _side_view(t, s, torso_t, z, {"l": (zf, zf), "r": (zf, zf)},
                          {"l": (uarm, farm), "r": (5 + zf, 8 + zf)}, torso_t - 10)

    if ex in ("shoulder_abduction", "hip_abduction"):
        lean = (2 + 18 * f("trunk_lean")) * -1  # lean away from the moving (left, +x) side
        sho_mid = s["torso"] * d(180 + lean)
        j = {"hip_l": np.array([s["hw"] / 2, 0.0]) + z, "hip_r": np.array([-s["hw"] / 2, 0.0]) + z,
             "shoulder_l": sho_mid + np.array([s["sw"] / 2, 0.0]), "shoulder_r": sho_mid - np.array([s["sw"] / 2, 0.0])}
        if ex == "shoulder_abduction":
            arm_l = (ang - lean, ang - lean + 55 * f("elbow_bent"))
            leg_l = (2 + zf, 2 + zf)
        else:
            arm_l = (8 + zf, 8 + zf)
            leg_l = (ang, ang + 28 * f("knee_bent"))
        for k, (tt, st) in {"l": leg_l, "r": (-3 + zf, -3 + zf)}.items():
            j[f"knee_{k}"] = j[f"hip_{k}"] + s["thigh"] * d(tt)
            j[f"ankle_{k}"] = j[f"knee_{k}"] + s["shank"] * d(st)
            j[f"heel_{k}"] = j[f"ankle_{k}"] + np.array([0.0, 0.02])
            j[f"foot_{k}"] = j[f"ankle_{k}"] + np.array([0.03 if k == "l" else -0.03, 0.04])
        for k, (ut, ft) in {"l": arm_l, "r": (-8 + zf, -8 + zf)}.items():
            j[f"elbow_{k}"], j[f"wrist_{k}"] = _arm(j[f"shoulder_{k}"], ut, ft, s)
        j["nose"] = sho_mid + s["head"] * d(180 + lean)
        return j

    if ex == "glute_bridge":
        table_e = extra["bridge_e"]
        table_h = extra["bridge_h"]
        e = np.interp(ang, table_h, table_e)
        ankle_x = extra["bridge_ankle_x"] * (1 + 0.35 * f("feet_too_far"))
        sho = np.array([-s["torso"], 0.0]) + z
        hip = sho + s["torso"] * np.stack([np.cos(np.radians(e)), -np.sin(np.radians(e))], -1)
        ankle = np.stack([ankle_x, zf], -1)
        knee = _two_link_ik(hip, ankle, s["thigh"], s["shank"], bend_up=True)
        j = {"hip_l": hip, "hip_r": hip.copy(), "shoulder_l": sho, "shoulder_r": sho.copy()}
        for k in ("l", "r"):
            j[f"knee_{k}"], j[f"ankle_{k}"] = knee.copy(), ankle.copy()
            j[f"heel_{k}"] = ankle - np.array([0.25 * s["foot"], 0.0])
            j[f"foot_{k}"] = ankle + np.array([s["foot"], -0.02])
            j[f"elbow_{k}"], j[f"wrist_{k}"] = _arm(sho, 90 + zf, 90 + zf, s)
        j["nose"] = sho + np.array([-s["head"], -0.02])
        return j

    if ex == "bird_dog":
        thigh = -(ang - 90)
        knee_ang = 90 + 85 * np.clip(p / 0.4, 0, 1) - 45 * f("knee_bent")
        shank = thigh - (180 - knee_ang)
        arm_raise = 90 * np.clip(p, 0, 1.05) * (1 - 0.7 * f("arm_not_raised"))
        return _side_view(t, s, 90 + zf, z, {"l": (thigh, shank), "r": (zf, -90 + zf)},
                          {"l": (zf, zf), "r": (arm_raise, arm_raise)}, 100 + zf)

    raise ValueError(ex)


def _bridge_tables(s: dict[str, float]) -> dict:
    """Maps glute-bridge hip elevation to the hip angle the engine measures, for this body."""
    ankle_x = 0.55 * (s["thigh"] + s["shank"])
    es = np.linspace(-15, 60, 300)
    sho = np.array([-s["torso"], 0.0])
    hip = sho + s["torso"] * np.stack([np.cos(np.radians(es)), -np.sin(np.radians(es))], -1)
    ankle = np.tile([ankle_x, 0.0], (len(es), 1))
    knee = _two_link_ik(hip, ankle, s["thigh"], s["shank"], bend_up=True)
    h = angle_at(np.tile(sho, (len(es), 1)), hip, knee)
    # The hip angle peaks at 180 deg and then falls again; only the rising branch is invertible.
    top = int(np.argmax(h)) + 1
    return {"bridge_e": es[:top], "bridge_h": h[:top], "bridge_ankle_x": ankle_x}


LM_OF = {
    "nose": 0, "shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14, "wrist_l": 15, "wrist_r": 16,
    "hip_l": 23, "hip_r": 24, "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28,
    "heel_l": 29, "heel_r": 30, "foot_l": 31, "foot_r": 32,
}
FACE_FROM_NOSE = {1: (-0.01, -0.012), 2: (-0.015, -0.013), 3: (-0.02, -0.012), 4: (0.01, -0.012), 5: (0.015, -0.013),
                  6: (0.02, -0.012), 7: (-0.035, -0.005), 8: (0.035, -0.005), 9: (-0.008, 0.015), 10: (0.008, 0.015)}
HAND_FROM_WRIST = {17: (15, 0.02), 18: (16, 0.02), 19: (15, 0.03), 20: (16, 0.03), 21: (15, 0.015), 22: (16, 0.015)}


def _schedule(n_reps, hold_s, subj, rng, faults_avail, ex):
    """Per-rep timing, peak progress and fault draws. Returns frame arrays."""
    segs = []  # (phase, n_frames, p_from, p_to, rep_index)
    reps = []
    segs.append(("rest", int(rng.uniform(0.8, 2.0) * FPS), 0.0, 0.0, -1))
    for r in range(n_reps):
        bad = rng.random() < subj.fault_rate
        faults = [f for f in faults_avail if bad and rng.random() < 0.6]
        incomplete = rng.random() < 0.15 + 0.3 * max(0.0, 1 - subj.rom_limit)
        if ex == "mini_squat" and "too_deep" in faults:
            peak = float(rng.uniform(2.4, 2.8))
        elif incomplete:
            peak = float(rng.uniform(0.45, 0.85))
            faults.append("incomplete_rom")
        else:
            peak = float(rng.uniform(1.05, 1.18))
        short_hold = rng.random() < 0.12 + 0.3 * subj.fault_rate
        hold = 0.0 if incomplete else hold_s * (rng.uniform(0.2, 0.6) if short_hold else rng.uniform(1.05, 1.35))
        move = rng.uniform(0.8, 1.8) / subj.speed
        back = rng.uniform(0.8, 1.8) / subj.speed
        severities = {f: float(rng.uniform(0.75, 1.0)) for f in faults if f not in ("incomplete_rom", "too_deep")}
        rep = {"faults": faults, "peak": peak, "hold_s": hold, "hold_target": hold_s, "severity": severities, "index": r}
        reps.append(rep)
        top = max(peak, 1.0) if not incomplete else peak
        segs.append(("moving", max(2, int(move * FPS)), 0.0, top, r))
        if hold > 0:
            segs.append(("hold", max(1, int(hold * FPS)), top, top, r))
        segs.append(("returning", max(2, int(back * FPS)), top, 0.0, r))
        segs.append(("rest", int(rng.uniform(0.6, 1.6) * FPS), 0.0, 0.0, -1))

    t = sum(n for _, n, *_ in segs)
    p = np.zeros(t)
    phase = np.zeros(t, np.int8)
    rep_idx = np.full(t, -1)
    pos = 0
    for name, n, a, b, r in segs:
        u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2 if name in ("moving", "returning") else np.zeros(n)
        p[pos:pos + n] = a + (b - a) * u if name != "hold" else a
        if name == "hold":
            p[pos:pos + n] = a + rng.normal(0, 0.01, n)
        phase[pos:pos + n] = PHASE_INDEX[name]
        rep_idx[pos:pos + n] = r
        pos += n
    return p, phase, rep_idx, reps


def _rep_score(rep: dict) -> float:
    s = 1.0
    if "incomplete_rom" in rep["faults"]:
        s -= 0.6 * (1 - rep["peak"])
    s -= 0.25 * sum(1 for f in rep["faults"] if f != "incomplete_rom")
    if rep["hold_target"] > 0:
        s -= 0.25 * max(0.0, 1 - rep["hold_s"] / rep["hold_target"])
    return float(np.clip(s, 0, 1))


def generate_clip(ex: str, subj: Subject, rng: np.random.Generator, clip_no: int = 0) -> Clip:
    spec = SPECS[ex]
    s = subj.seg
    extra = _bridge_tables(s) if ex == "glute_bridge" else {}
    p, phase, rep_idx, reps = _schedule(int(rng.integers(3, 8)), spec.hold_seconds, subj, rng, FAULTS_BY_EXERCISE[ex], ex)
    t = len(p)

    sev = {}
    for f in FAULTS_BY_EXERCISE[ex]:
        arr = np.zeros(t)
        for rep in reps:
            if f in rep["severity"]:
                m = rep_idx == rep["index"]
                # Faults build up with the movement, like real compensation patterns.
                arr[m] = rep["severity"][f] * np.clip(p[m] / 0.6, 0, 1)
        sev[f] = arr
    joints = pose_for(ex, p, sev, s, extra)

    # Ground-truth fault frames from clean geometry.
    fault_names = np.zeros(t, np.int32)
    in_rep = rep_idx >= 0
    for f in FAULTS_BY_EXERCISE[ex]:
        if f == "too_deep":
            knee = angle_at(joints["hip_l"], joints["knee_l"], joints["ankle_l"])
            m = in_rep & (knee < 100)
        else:
            m = in_rep & (sev[f] > 0.5)
        fault_names[m] |= faults_to_mask([f])
    for rep in reps:
        if "incomplete_rom" in rep["faults"]:
            fault_names[rep_idx == rep["index"]] |= faults_to_mask(["incomplete_rom"])
    score = np.full(t, np.nan, np.float32)
    for rep in reps:
        score[rep_idx == rep["index"]] = _rep_score(rep)

    lms = _render(joints, ex, spec.view, subj, rng)
    side = "left"
    if rng.random() < 0.5:
        lms = mirror(lms)
        side = "right"
    aspect = float(rng.choice([16 / 9, 4 / 3, 9 / 16]))
    lms[..., 0] = 0.5 + (lms[..., 0] - 0.5) / aspect

    clip = Clip(
        clip_id=f"{subj.id}_{ex}_{clip_no:02d}", dataset="synthetic", subject_id=subj.id, exercise_id=ex,
        landmarks=lms, side=side, view=spec.view, aspect=aspect, phase=phase,
        faults=fault_names, faults_known=True, score=score,
        meta={"reps": [{k: v for k, v in r.items() if k != "severity"} | {"score": _rep_score(r)} for r in reps]},
    )
    clip.validate()
    return clip


def _render(joints: dict[str, np.ndarray], ex: str, view: str, subj: Subject, rng: np.random.Generator) -> np.ndarray:
    """Body coords -> (T, 33, 4) square image coords with camera, jitter and MediaPipe-style failures."""
    t = len(next(iter(joints.values())))
    pts = np.zeros((t, 33, 2))
    for name, idx in LM_OF.items():
        arr = joints[name]
        pts[:, idx] = arr if arr.ndim == 2 else np.broadcast_to(arr, (t, 2))
    if view == "side":
        # Far side sits slightly behind the near side.
        for name, idx in LM_OF.items():
            if name.endswith("_r"):
                pts[:, idx] += np.array([0.012, -0.006])
    for i, (dx, dy) in FACE_FROM_NOSE.items():
        pts[:, i] = pts[:, 0] + np.array([dx, dy])
    for i, (w, off) in HAND_FROM_WRIST.items():
        pts[:, i] = pts[:, w] + off

    # Camera: tilt, scale-to-fit with margin, random placement.
    th = np.radians(subj.tilt_deg + rng.normal(0, 1.5))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = pts @ rot.T
    lo, hi = pts.reshape(-1, 2).min(0), pts.reshape(-1, 2).max(0)
    fill = rng.uniform(0.55, 0.85)
    scale = fill / max(hi - lo)
    pts = (pts - lo) * scale
    span = (hi - lo) * scale
    pts += np.array([rng.uniform(0.02, 0.98 - span[0]) if span[0] < 0.96 else 0.02,
                     rng.uniform(0.02, 0.98 - span[1]) if span[1] < 0.96 else 0.02])

    # Jitter: white noise plus slow drift.
    drift = np.cumsum(rng.normal(0, subj.noise * 0.15, (t, 1, 2)), axis=0)
    drift -= drift.mean(0)
    pts += rng.normal(0, subj.noise, pts.shape) + drift

    vis = np.full((t, 33), 0.95) - rng.uniform(0, 0.08, (t, 33))
    if view == "side":
        far = [idx for n, idx in LM_OF.items() if n.endswith("_r")]
        vis[:, far] = rng.uniform(0.35, 0.75, (t, len(far)))
    # Occlusion bursts on the near side and occasional left/right swaps.
    for _ in range(rng.poisson(0.8)):
        a = int(rng.integers(0, t))
        n = int(rng.integers(5, 25))
        near = [idx for nm, idx in LM_OF.items() if nm.endswith("_l")]
        vis[a:a + n, near] = rng.uniform(0.1, 0.5, (len(vis[a:a + n]), len(near)))
    if view == "side":
        for _ in range(rng.poisson(0.5)):
            a = int(rng.integers(0, t))
            n = int(rng.integers(3, 12))
            perm = list(range(33))
            for nm, idx in LM_OF.items():
                if nm.endswith("_l"):
                    perm[idx], perm[LM_OF[nm[:-1] + "r"]] = LM_OF[nm[:-1] + "r"], idx
            pts[a:a + n] = pts[a:a + n][:, perm]
    z = rng.normal(0, 0.05, (t, 33, 1))
    return np.concatenate([pts, z, vis[..., None]], axis=-1).astype(np.float32)


def generate_dataset(n_subjects: int = 24, clips_per_exercise: int = 2, seed: int = 0) -> list[Clip]:
    rng = np.random.default_rng(seed)
    clips: list[Clip] = []
    for i in range(n_subjects):
        subj = make_subject(i, rng)
        for ex in APP_EXERCISES:
            for c in range(clips_per_exercise):
                clips.append(generate_clip(ex, subj, rng, c))
    return clips


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic pose_v2 clips")
    ap.add_argument("--subjects", type=int, default=24)
    ap.add_argument("--clips-per-exercise", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ml/data/raw/synthetic.parquet")
    args = ap.parse_args()
    from ml.data.store import write_clips

    clips = generate_dataset(args.subjects, args.clips_per_exercise, args.seed)
    write_clips(clips, args.out)
    print(f"wrote {len(clips)} clips to {args.out}")


if __name__ == "__main__":
    main()

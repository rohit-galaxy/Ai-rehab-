"""Export the pose model to ONNX, quantize to int8 (static QDQ), verify parity and benchmark.

    python -m ml.export.onnx_export [--ckpt ml/artifacts/pose_model.pt]

Outputs fp32 + int8 models, a metadata JSON the browser reads (labels, window, feature
version), and ml/artifacts/metrics/export.json with parity, agreement, size and latency.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from ml.config import params, path
from ml.data.build import load_split
from ml.data.dataset import features
from ml.eval.aggregate import window_starts
from ml.models.heads import InferenceWrapper, PoseModel
from ml.schema import BODY_JOINTS, EXERCISES, FAULTS, FEATURE_VERSION, N_BODY, N_CHANNELS, PHASES
from ml.tracking import write_metrics

OUTPUTS = ["phase", "exercise", "score", "faults"]


def sample_windows(split: str, length: int, n: int, seed: int = 0) -> np.ndarray:
    clips = load_split(split)
    rng = np.random.default_rng(seed)
    xs = []
    for c in rng.permutation(len(clips))[: max(1, n // 4)]:
        clip = clips[c]
        starts = window_starts(clip.n_frames, length, length // 2)
        for a in rng.choice(starts, size=min(4, len(starts)), replace=False):
            xs.append(features(clip, int(a), length))
    return np.stack(xs[:n]).astype(np.float32)


class Calib(CalibrationDataReader):
    def __init__(self, xs: np.ndarray):
        self.it = iter([{"pose": x[None]} for x in xs])

    def get_next(self):
        return next(self.it, None)


def bench(sess: ort.InferenceSession, x: np.ndarray, n: int = 200) -> dict:
    for _ in range(10):
        sess.run(None, {"pose": x})
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"pose": x})
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def session(model_path) -> ort.InferenceSession:
    # One thread approximates onnxruntime-web's default wasm backend.
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def export(ckpt_path: str) -> dict:
    p = params()
    ex = p["export"]
    ckpt = torch.load(path(ckpt_path), map_location="cpu", weights_only=True)
    model = PoseModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    net = InferenceWrapper(model.eval())
    length = ckpt["window"]["length"]
    dummy = torch.zeros(1, length, N_BODY, N_CHANNELS)

    test = sample_windows("test", length, 512, seed=1)
    with torch.no_grad():
        ref = [t.numpy() for t in net(torch.from_numpy(test))]

    fp32, int8 = path(ex["onnx"]), path(ex["onnx_int8"])
    fp32.parent.mkdir(parents=True, exist_ok=True)
    # Export a copy: tracing can touch BatchNorm running stats on the live module.
    torch.onnx.export(copy.deepcopy(net), dummy, str(fp32), input_names=["pose"], output_names=OUTPUTS, opset_version=17,
                      dynamic_axes={"pose": {0: "batch"}, **{o: {0: "batch"} for o in OUTPUTS}}, dynamo=False)
    onnx.checker.check_model(onnx.load(str(fp32)))

    pre = fp32.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    calib = sample_windows("val", length, 256)
    quantize_static(str(pre), str(int8), Calib(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)

    s32, s8 = session(fp32), session(int8)
    o32 = s32.run(None, {"pose": test})
    o8 = s8.run(None, {"pose": test})
    report = {
        "fp32_max_abs_diff": float(max(np.abs(a - b).max() for a, b in zip(ref, o32))),
        "int8_exercise_agreement": float((o8[1].argmax(1) == ref[1].argmax(1)).mean()),
        "int8_phase_agreement": float((o8[0].argmax(-1) == ref[0].argmax(-1)).mean()),
        "int8_fault_agreement": float(((o8[3] > 0.5) == (ref[3] > 0.5)).mean()),
        "int8_score_mae": float(np.abs(o8[2] - ref[2]).mean()),
        "size_kb": {"fp32": fp32.stat().st_size / 1024, "int8": int8.stat().st_size / 1024},
        "latency_1thread": {"fp32": bench(s32, test[:1]), "int8": bench(s8, test[:1])},
        "checkpoint": ckpt.get("name", ckpt_path),
    }

    meta = {
        "feature_version": FEATURE_VERSION, "window": length, "stride": ckpt["window"]["stride"],
        "body_joints": BODY_JOINTS, "exercises": EXERCISES, "phases": PHASES, "faults": FAULTS,
        "temperature": float(model.temperature), "backbone": ckpt["config"]["backbone"],
        "test_metrics": {k: v for k, v in ckpt.get("metrics", {}).items() if isinstance(v, (int, float))},
    }
    web = path(ex["web_dir"])
    web.mkdir(parents=True, exist_ok=True)
    shutil.copy(int8, web / "pose_model.int8.onnx")
    (web / "pose_model.json").write_text(json.dumps(meta, indent=2))
    path("ml/artifacts/pose_model.json").write_text(json.dumps(meta, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ml/artifacts/pose_model.pt")
    report = export(ap.parse_args().ckpt)
    write_metrics("export", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

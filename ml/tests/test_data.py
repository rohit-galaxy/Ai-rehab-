import numpy as np
import pytest

from ml.baselines.rules_engine import run_rules
from ml.data.build import assign_splits
from ml.data.converters import convert
from ml.data.dataset import BODY_MIRROR, WindowDataset, window_labels
from ml.data.normalize import mirror, normalize_window, resample
from ml.data.store import read_clips, write_clips
from ml.data.synthetic import generate_clip, generate_dataset, make_subject
from ml.schema import APP_EXERCISES, N_BODY, Clip


@pytest.fixture(scope="module")
def clips():
    return generate_dataset(n_subjects=3, clips_per_exercise=1, seed=7)


def test_every_app_exercise_generates_valid_clips(clips):
    assert {c.exercise_id for c in clips} == set(APP_EXERCISES)
    for c in clips:
        c.validate()
        assert (c.phase >= 0).all() and c.faults_known
        assert np.isfinite(c.landmarks).all()


def test_parquet_roundtrip(tmp_path, clips):
    write_clips(clips, tmp_path / "x.parquet")
    back = read_clips(tmp_path / "x.parquet")
    assert [c.clip_id for c in back] == [c.clip_id for c in clips]
    np.testing.assert_array_equal(back[0].landmarks, clips[0].landmarks)
    np.testing.assert_array_equal(back[0].faults, clips[0].faults)


def test_mirror_is_an_involution(clips):
    lm = clips[0].landmarks
    np.testing.assert_allclose(mirror(mirror(lm)), lm, atol=1e-6)
    assert sorted(BODY_MIRROR) == list(range(N_BODY))


def test_normalization_is_translation_and_scale_invariant(clips):
    lm = clips[0].landmarks[:64].copy()
    a = normalize_window(lm, 1.0)
    moved = lm.copy()
    moved[..., :2] = moved[..., :2] * 0.5 + 0.2
    b = normalize_window(moved, 1.0)
    np.testing.assert_allclose(a[..., :2], b[..., :2], atol=1e-4)


def test_resample_preserves_duration():
    x = np.arange(60, dtype=np.float32)[:, None]
    y = resample(x, 60.0, 30.0)
    assert len(y) == 30 and y[-1, 0] == pytest.approx(58, abs=1)


def test_rules_engine_counts_reps_on_clean_data():
    rng = np.random.default_rng(3)
    subj = make_subject(0, rng)
    subj.noise, subj.tilt_deg, subj.fault_rate = 0.0005, 0.0, 0.0
    errors = []
    for ex in APP_EXERCISES:
        c = generate_clip(ex, subj, rng)
        gt = sum(1 for r in c.meta["reps"] if "incomplete_rom" not in r["faults"])
        errors.append(abs(run_rules(c).rep_count - gt))
    assert np.mean(errors) <= 0.5


def test_window_labels_mask_padding_and_unknown_faults(clips):
    c = clips[0]
    y = window_labels(c, c.n_frames - 10, 64, 4)
    assert (y["phase"][10:] == -1).all()
    unknown = Clip(clip_id="u", dataset="x", subject_id="s", exercise_id="squat", landmarks=c.landmarks[:80])
    assert (window_labels(unknown, 0, 64, 4)["faults"] == -1).all()


def test_window_dataset_shapes(clips):
    ds = WindowDataset(clips, length=64, stride=32, train=True)
    b = ds[0]
    assert b["x"].shape == (64, N_BODY, 4) and b["faults"].shape == (8,)


def test_splits_are_frozen_for_known_subjects(clips):
    first = assign_splits(clips, {"val": 0.15, "test": 0.34}, 0, {})
    again = assign_splits(clips, {"val": 0.15, "test": 0.34}, 123, first)
    assert first == again
    assert "test" in first.values()


def test_ui_prmd_converter(tmp_path):
    d = tmp_path / "Segmented Movements" / "Kinect" / "Positions"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.savetxt(d / "m07_s03_e01_positions.txt", rng.normal(0, 0.3, (40, 66)), delimiter=",")
    inc = tmp_path / "Incorrect Segmented Movements" / "Kinect" / "Positions"
    inc.mkdir(parents=True)
    np.savetxt(inc / "m07_s03_e02_positions_inc.txt", rng.normal(0, 0.3, (40, 66)), delimiter=",")
    out = convert("ui_prmd", tmp_path)
    assert len(out) == 2
    assert {c.exercise_id for c in out} == {"shoulder_abduction"}
    assert sorted(float(c.score[0]) for c in out) == [0.0, 1.0]
    for c in out:
        c.validate()
        assert c.meta["source"] == "kinect"

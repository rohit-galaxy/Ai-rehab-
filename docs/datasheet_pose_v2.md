# Datasheet: pose_v2

**What it is.** Sequences of 33 MediaPipe BlazePose landmarks (x, y, z, visibility) at 30 fps, one row per clip in Parquet, with per-frame phase / active / fault labels and a quality score where a source provides them. Contract: `ml/schema.py`; browser mirror: `frontend/src/ai/poseSchema.ts` (parity-tested).

**Sources.** (1) Synthetic kinematic generator (`ml/data/synthetic.py`): the only source in the committed build. (2) Converters for REHAB24-6, KIMORE, UI-PRMD and your own videos, which are written and unit-tested on synthetic stand-in files but **not yet run on the real downloads**; column names and layouts must be checked against the actual releases. REHAB24-6 and KIMORE-RGB are re-processed with MediaPipe; UI-PRMD and KIMORE-Kinect go through an orthographic Kinect projection (`source: kinect`, perfect visibility, no jitter, so a domain gap).

**Labels.** Synthetic: exact from generator geometry before corruption. Real datasets: rep boundaries and correct/incorrect only; moving/hold/returning and fault ids are unknown (masked in the loss, never treated as negatives).

**Splits.** By subject, stratified per dataset, frozen in `splits.json` (new subjects only are assigned on rebuild). Test-set hash is recorded.

**Known limits.** Synthetic results overstate real-world performance. Adults only, no pathological gait, limited camera angles, and the fault taxonomy covers the 8 app exercises only. Not a medical dataset; scores are movement-quality proxies, not clinical assessments.

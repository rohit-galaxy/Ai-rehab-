# AI Rehab: exercise coach with an AI engineering backbone

Camera-based post-surgery rehab coach (MediaPipe + Tamil audio cues) extended into an end-to-end AI engineering project: neural form models, a local SLM coach with RAG, a dropout-risk forecaster, and MLOps gates.

> **Not medical advice.** This is a research and portfolio demo. It has not been validated clinically and must not be used to diagnose, treat or monitor real patients.

```mermaid
flowchart LR
  cam[Webcam] --> mp[MediaPipe pose]
  mp --> rules[Rules engine]
  rules --> cues[Tamil audio cues]
  mp --> onnx["int8 ONNX pose model (Web Worker)"]
  onnx -->|shadow or active| fuse[Fusion with rules veto]
  fuse --> cues
  onnx -->|shadow stats| api[FastAPI]
  api --> db[("Postgres + pgvector")]
  api --> coach["Coach agent: guardrail, tools, RAG, Ollama SLM"]
  api --> report["Report writer + faithfulness check"]
  api --> risk["Risk forecaster + SHAP"]
```

## Quick start
```bash
cp .env.example .env            # fill JWT_SECRET and POSTGRES_PASSWORD (openssl rand -hex 32)
# demo logins are only seeded when APP_ENV=dev or SEED_DEMO=true
docker compose up --build       # db, ollama, backend, frontend
docker compose exec ollama ollama pull qwen2.5:3b-instruct
```
Local development:
```bash
cd backend && python -m pytest -q                       # 18 tests (+1 pgvector test, see below)
cd frontend && npm i && npx vitest run
python -m pytest ml/tests -q                            # use ml/.venv
TEST_POSTGRES_URL=postgresql+psycopg://... python -m pytest backend/tests/test_pgvector.py   # needs pgvector
```
The neural pose model runs in **shadow mode** by default. `VITE_NEURAL_MODE=active` lets it add confident fault cues on top of the rules engine; the rules keep the veto. Promotion criteria are in `docs/model_cards/pose_model.md`.

## Security notes
- The API refuses to start outside `ENV=dev` with a default or short `JWT_SECRET`.
- Login is rate limited per IP and locked out per phone number after repeated failures; chat is rate limited and capped at two concurrent generations.
- Postgres and Ollama are not published to the host in `docker-compose.yml`.
- Physio endpoints only see their own patients; the coach's tools are scoped to the logged-in patient.
- Checkpoints load with `torch.load(weights_only=True)`.
- Known gap: the JWT lives in `localStorage` (1 day expiry). An httpOnly cookie plus CSRF protection would be the next hardening step.

## ML workflow
```bash
python -m ml.data.extract_all ml/data/raw/rehab24_6/videos --workers 4   # MediaPipe over videos in parallel (cached)
python -m ml.data.build                  # pose_v2 + frozen subject splits (enable datasets in ml/params.yaml)
python -m ml.baselines.run               # rules engine + LightGBM
python -m ml.train.ladder --backbones tcn   # scratch vs pretrained, label-scarcity -> docs/results.md
python -m ml.export.onnx_export          # int8 ONNX -> frontend/public/models
PYTHONPATH=backend python -m ml.risk.train
python -m ml.eval.gates                  # CI metric gates
```
Training writes the best weights so far to `ml/artifacts/<name>.pt.partial` after every improving epoch, so a killed Colab or Kaggle session still leaves a usable model. GPU runs: see `colab_train.ipynb` (Kaggle works the same way with "Save and Run All").

## Results
See `docs/results.md`. Headline metrics are computed on the real-data test split named in `eval.headline_dataset` (`ml/params.yaml`); every dataset, synthetic included, is reported separately.

## Limitations
- Real datasets have limited labels: UI-PRMD has exercise and correct/incorrect only; phase, fault and rep metrics come from synthetic data or REHAB24-6 repetition segmentation.
- The risk forecaster is trained on simulated patients.
- The SLM report writer fine-tune is scripted (`ml/llm`) but has not been run.
- Single-person, adult, front or side camera views only.

## Data and citations
Raw data is not redistributed and is excluded from git. Use is subject to each licence:
- **REHAB24-6** (Černek et al., 2024), [Zenodo 13305826](https://zenodo.org/records/13305826). Academic and non-commercial use only; cite the dataset paper.
- **KIMORE** (Capecci et al., 2019, IEEE TNSRE), [UNIVPM VRAI Lab](https://vrai.dii.univpm.it/content/kimore-dataset).
- **UI-PRMD** (Vakanski et al., 2018), University of Idaho.

See `docs/datasheet_pose_v2.md` and `docs/model_cards/`.

# AI Rehab: exercise coach with an AI engineering backbone

Camera-based post-surgery rehab coach (MediaPipe + Tamil audio cues) extended into an end-to-end AI engineering project.

```
Browser: camera -> MediaPipe -> rules engine -> Tamil cues
                              \-> int8 ONNX pose model (Web Worker, shadow mode) -> /api/ai/shadow
Backend: FastAPI + Postgres(pgvector)
         coach agent (guardrail -> tools -> RAG -> local SLM via Ollama) | report writer (schema + faithfulness check)
         dropout-risk forecaster (LightGBM + TreeSHAP) | monitoring
ML:      ml/ data platform -> baselines -> neural ladder -> ONNX export -> CI gates (DVC + MLflow)
```

## Quick start
```bash
docker compose up --build                        # db, ollama, backend, frontend
docker compose exec ollama ollama pull qwen2.5:3b-instruct
# local dev
cd backend && python -m pytest -q                # 12 tests
cd frontend && npm i && npx vitest run
cd ml && python -m pytest tests -q               # (use ml/.venv; PYTHONPATH=backend for risk/llm modules)
```

## ML workflow
```bash
python -m ml.data.build                  # pose_v2 + frozen subject splits (enable real datasets in ml/params.yaml)
python -m ml.baselines.run               # rules engine + LightGBM
python -m ml.train.ladder --quick        # all backbones, scratch vs pretrained, label-scarcity -> docs/results.md
python -m ml.export.onnx_export          # int8 ONNX -> frontend/public/models
PYTHONPATH=backend python -m ml.risk.train
python -m ml.eval.gates                  # CI metric gates
```
Colab: clone the repo, `pip install -r ml/requirements.txt`, run the same commands (GPU is picked up automatically).

## Results and honesty
Numbers in `docs/results.md` and the model cards are on a **synthetic** test split and **simulated** patients. The real-dataset converters (REHAB24-6, KIMORE, UI-PRMD) are written and tested on stand-in files but have not been run on the actual downloads; the SLM fine-tune is scripted but not run. See `docs/datasheet_pose_v2.md` and `docs/model_cards/`.

Measured on this CPU (1 thread): int8 pose model 383 KB, p95 under 1 ms per window, 100% exercise-prediction agreement with fp32.

## Next steps
1. Download the public datasets, enable them in `ml/params.yaml`, rebuild, re-run the ladder.
2. Run `ml/llm/train_qlora.py` on Colab and compare with `ml.llm.eval_llm`.
3. Record your own clips (`video_folder` converter) for a real-camera test set; only then consider promoting the model from shadow mode.

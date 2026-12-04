# Model card: dropout-risk forecaster

**Task.** Probability that a patient does nothing for the next 7 days, from the last 14 days of sessions, form scores and pain. LightGBM, isotonic-calibrated; TreeSHAP contributions are shown to the physio. Fallback: a transparent rule score when the model or `lightgbm` is unavailable (the API reports which one served).

**Data caveat (read this).** No public dataset of this kind exists. Everything is trained and evaluated on **simulated patients** (`ml/risk/simulator.py`) in which dropout follows latent motivation. Reported AUC (about 0.96 for logistic, LightGBM and GRU alike) shows the pipeline works and that calibration is sound on simulated data; it says nothing about real patients. Retrain and re-gate on real session logs before relying on it.

**Intended use.** Prioritise which patients a physio contacts first. Not for clinical decisions, and not shown to patients.

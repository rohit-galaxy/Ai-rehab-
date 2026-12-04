# Pose model results

Frozen test split, feature version `pose_v2`. Run mode: quick CPU smoke run (6 epochs, 6000 windows/epoch).
Rules are told the exercise, so they have no recognition or calibration numbers.

| Model | Exercise F1 | Phase F1 | Fault F1 | Rep MAE | Score MAE | Score rho | ECE | Params |
|---|---|---|---|---|---|---|---|---|
| lightgbm (baseline) | 1.000 | 0.852 | 0.745 | 0.117 | 0.032 | 0.883 | 0.000 | n/a |
| rules (baseline) | n/a | 0.646 | 0.689 | 0.383 | 0.412 | 0.504 | n/a | n/a |
| tcn | 1.000 | 0.938 | 0.642 | 0.133 | 0.033 | 0.865 | 0.000 | 290k |
| tcn + pretrain | 1.000 | 0.934 | 0.632 | 0.125 | 0.031 | 0.889 | 0.000 | 290k |
| tcn @ 0.1 labels | 1.000 | 0.901 | 0.564 | 0.164 | 0.052 | 0.675 | 0.000 | 290k |
| tcn + pretrain @ 0.1 labels | 1.000 | 0.894 | 0.482 | 0.125 | 0.056 | 0.591 | 0.000 | 290k |
| gru | 1.000 | 0.883 | 0.517 | 0.125 | 0.058 | 0.536 | 0.000 | 150k |
| gru + pretrain | 1.000 | 0.896 | 0.468 | 0.102 | 0.056 | 0.598 | 0.000 | 150k |
| stgcn | 1.000 | 0.888 | 0.628 | 0.289 | 0.048 | 0.743 | 0.000 | 207k |
| stgcn + pretrain | 1.000 | 0.889 | 0.616 | 0.234 | 0.042 | 0.834 | 0.001 | 207k |
| transformer | 0.999 | 0.642 | 0.594 | 0.273 | 0.062 | 0.789 | 0.001 | 303k |
| transformer + pretrain | 0.999 | 0.554 | 0.510 | 0.633 | 0.068 | 0.697 | 0.001 | 303k |

## Full run: synthetic + UI-PRMD pooled (Kaggle T4, 25 epochs, 15 pretrain epochs)

> Superseded. These numbers pool synthetic and real test clips, so they are not a real-data benchmark. UI-PRMD has no phase, fault or rep labels, so the phase, fault and rep columns below come from the 128 synthetic clips only. Re-run with the updated evaluation, which reports UI-PRMD alone as the headline and synthetic separately.

| Model | Exercise F1 | Phase F1 | Fault F1 | Rep MAE | Score MAE | Score rho | ECE | Params |
|---|---|---|---|---|---|---|---|---|
| lightgbm (baseline) | 0.850 | 0.852 | 0.742 | 0.070 | 0.327 | 0.261 | 0.016 | n/a |
| rules (baseline) | n/a | 0.646 | 0.689 | 0.530 | 0.433 | 0.283 | n/a | n/a |
| tcn | 0.821 | 0.977 | 0.738 | 0.006 | 0.345 | 0.211 | 0.010 | 290k |
| tcn + pretrain | 0.787 | 0.976 | 0.730 | 0.163 | 0.362 | 0.145 | 0.012 | 290k |
| tcn @ 0.1 labels | 0.437 | 0.930 | 0.655 | 0.040 | 0.388 | 0.030 | 0.104 | 290k |
| tcn + pretrain @ 0.1 labels | 0.438 | 0.928 | 0.647 | 0.028 | 0.387 | 0.052 | 0.107 | 290k |
| gru | 0.799 | 0.973 | 0.738 | 0.008 | 0.379 | 0.082 | 0.010 | 150k |
| gru + pretrain | 0.762 | 0.970 | 0.741 | 0.191 | 0.375 | 0.083 | 0.015 | 150k |
| stgcn | 0.806 | 0.960 | 0.725 | 0.027 | 0.343 | 0.205 | 0.015 | 207k |
| stgcn + pretrain | 0.791 | 0.959 | 0.723 | 0.023 | 0.351 | 0.183 | 0.014 | 207k |
| transformer | 0.813 | 0.977 | 0.741 | 0.152 | 0.370 | 0.120 | 0.011 | 303k |
| transformer + pretrain | 0.817 | 0.975 | 0.734 | 0.492 | 0.362 | 0.132 | 0.008 | 303k |

On the synthetic part, neural models beat LightGBM on phase segmentation (0.96–0.98 vs 0.85) and tie it on faults. Masked-joint pretraining does not help at full label budget.

Score MAE for the rules engine compares its fraction-of-correct-reps against the graded quality score, so it measures how far the production heuristic is from a graded quality target.

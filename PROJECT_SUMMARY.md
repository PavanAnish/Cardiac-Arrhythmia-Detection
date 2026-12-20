# CardioSense — Final Research Summary

**Status:** Completed (Research-Only Prototype; **Not Clinically Validated**)  
**Dataset:** PTB-XL 1.0.3 (`21,799` 12-lead ECGs, `18,869` patients, `100 Hz`, `10 s` = `1000 × 12` samples, raw mV)  
**Task:** Binary detection of `AFIB` presence in PTB-XL SCP codes (positive) vs. no `AFIB` annotation (negative; not necessarily healthy).

## 1. Split & Data Integrity
- **Train (Folds 1–8):** `17,418` records (`15,023` patients), `0` failed loads.
- **Validation (Fold 9):** `2,183` records (`1,942` patients; `151` positive, prevalence `0.0692`), `0` failed loads.
- **Held-Out Test (Fold 10):** `2,198` records (`1,904` patients; `152` positive, prevalence `0.0692`), `0` failed loads.
- **Patient overlap across train / validation / test:** `0`. Raw waveform files preserved without filtering, clipping, or quality-flag exclusions.

## 2. Model Development & Validation (Fold 9 Only)
Operating threshold selected on Fold 9 by maximizing sensitivity subject to $\text{specificity} \ge 0.90$.

| Model | Class Weight | Val AUROC | Val AUPRC | Threshold | Sensitivity | Specificity | Brier | 10-Bin ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic (`none`) | `1.0` | 0.7662 | 0.2304 | 0.1235 | 0.4437 | 0.9011 | 0.0595 | 0.0155 |
| Logistic (`balanced_ratio`) | `13.3832` | 0.7659 | 0.2231 | 0.6660 | 0.4238 | 0.9011 | 0.1884 | — |
| CompactCNN1D (`none`) | `1.0` | 0.9836 | **0.8741** | 0.0183 | 0.9603 | 0.9336 | **0.0160** | **0.0080** |
| CompactCNN1D (`balanced_ratio`) | `13.3832` | 0.9850 | 0.8330 | 0.2196 | 0.9669 | **0.9449** | 0.0286 | 0.0365 |
| **ResNet1D (`none`)** *(locked)* | `1.0` | 0.9886 | 0.8739 | 0.0252 | 0.9735 | 0.9203 | 0.0168 | 0.0098 |
| ResNet1D (`balanced_ratio`) | `13.3832` | **0.9900** | 0.8681 | 0.0785 | **0.9801** | 0.9035 | 0.0300 | 0.0415 |

## 3. Held-Out Final Test (Fold 10, Single Evaluation)
Frozen models and Fold-9 thresholds evaluated once on Fold 10 (`1,000`-resample 95% bootstrap CIs):

| Model (Role) | Threshold | AUROC (95% CI) | AUPRC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Precision | F1 | Brier | TN / FP / FN / TP |
|---|---:|---|---|---|---|---:|---:|---:|---|
| **ResNet1D (`none`)** *(primary)* | `0.0252` | **0.9778** (0.9613–0.9915) | **0.8866** (0.8426–0.9271) | **0.9605** (0.9281–0.9879) | 0.9242 (0.9131–0.9361) | 0.4850 | 0.6446 | 0.0198 | 1891 / 155 / 6 / 146 |
| CompactCNN1D (`none`) | `0.0183` | 0.9777 (0.9626–0.9903) | 0.8773 (0.8319–0.9248) | 0.9474 (0.9091–0.9808) | **0.9330** (0.9232–0.9431) | **0.5125** | **0.6651** | **0.0189** | 1909 / 137 / 8 / 144 |
| Logistic (`none`) | `0.1235` | 0.7384 (0.6952–0.7813) | 0.2121 (0.1642–0.2811) | 0.4145 (0.3381–0.4897) | 0.9037 (0.8907–0.9164) | 0.2423 | 0.3058 | 0.0603 | 1849 / 197 / 89 / 63 |

## 4. Explainability, Subgroups & Research UI
- **Validation Calibration & Subgroups:** `data/experiments/fold9_validation_analysis/reliability_and_threshold_curves.png` and `fold9_subgroup_analysis.csv`. Lower specificity was observed in rhythm/irregularity confounders (`AFLT`, `PACE`, `PVC`, `SBRAD`, `PAC`) and `pacemaker`/`baseline_drift` subgroups.
- **1D Grad-CAM & Lead Occlusion:** `explain_resnet1d.py` outputs under `data/experiments/explainability_v1/`.
- **Research-Only Local Web Inspector:** Run `.venv/bin/python app.py` and open `http://127.0.0.1:8765`.

# CardioSense

**CardioSense** is an explainable deep-learning research prototype for detecting whether a 12-lead ECG carries an `AFIB` annotation in **PTB-XL 1.0.3**.

> **Research-Only Disclaimer:** CardioSense is **not** a clinically validated diagnostic system and must not be used for patient care or clinical decision-making. A negative prediction means *no `AFIB` SCP annotation*, not a healthy or normal ECG.

---

## How This Model Can Be Helpful

- **Research Screening & Triage Prototyping:** Flags 12-lead ECGs likely to carry an `AFIB` rhythm annotation at high sensitivity (`96.05%` on held-out Fold 10) while maintaining `92.42%` specificity.
- **Reproducible Benchmarking:** Compares a **1D Residual Network (`ResNet1D`, primary)** against a **Compact 1D-CNN (`CompactCNN1D`)** and an **engineered-feature Logistic Regression** baseline on strict patient-level splits (`0` patient overlap).
- **Explainability & Error Analysis:** Provides **1D Grad-CAM** temporal heatmaps and **lead-wise occlusion sensitivity** to inspect which time windows and ECG leads drive predictions—useful for studying false-positive rhythm confounders (`AFLT`, `PACE`, `PVC`, `SBRAD`, `PAC`) and signal quality effects (`baseline_drift`, `static_noise`, `burst_noise`).

---

## Data Needed for Detection

To run inference with the frozen primary model ([best_none.pt](file:///Users/pavanvanish/Documents/Cardiac-AI/data/experiments/resnet1d_baseline_v1/best_none.pt)), each ECG must match the exact PTB-XL 100 Hz input specification:

| Requirement | Specification |
|---|---|
| **File format** | WFDB pair (`.hea` header + `.dat` binary signal) |
| **Shape** | `1000` samples × `12` leads (`10` seconds) |
| **Sampling rate** | `100 Hz` |
| **Signal units** | Raw physical units in **mV** (unfiltered, unnormalized) |
| **Lead order (12 leads)** | `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6` *(headers using `AVR`/`AVL`/`AVF` are accepted)* |
| **Signal quality** | Finite values only (`NaN`/`Inf` rejected) |

For running the repository scripts on PTB-XL 1.0.3:
- `data/ptbxl_database.csv` — PTB-XL metadata and official `strat_fold` (1–8 train, 9 validation, 10 held-out test)
- `data/waveforms/records100/...` — 100 Hz WFDB `.hea`/`.dat` recordings

---

## Primary Model Performance (Held-Out Fold 10)

Evaluated once on **Fold 10** (`2,198` ECGs across `1,904` patients; `152` AFIB positive / `2,046` negative; `6.92%` prevalence) using the frozen Fold-9 threshold (`0.0252`):

| Model | AUROC (Patient 95% CI) | AUPRC (Patient 95% CI) | Sensitivity | Specificity | Precision | Confusion Matrix (TN / FP / FN / TP) |
|---|---|---|---:|---:|---:|---|
| **ResNet1D (`none`)** *(primary)* | **0.9778** (0.9594–0.9910) | **0.8866** (0.8390–0.9263) | **0.9605** | 0.9242 | 0.4850 | 1891 / 155 / 6 / 146 |
| CompactCNN1D (`none`) | 0.9777 (0.9611–0.9898) | 0.8773 (0.8304–0.9222) | 0.9474 | **0.9330** | **0.5125** | 1909 / 137 / 8 / 144 |
| Logistic (`none`) | 0.7384 (0.6897–0.7820) | 0.2121 (0.1572–0.2863) | 0.4145 | 0.9037 | 0.2423 | 1849 / 197 / 89 / 63 |

*Note:* At `6.92%` prevalence, `155` false positives occur across `2,046` non-AFIB ECGs (`48.50%` precision), concentrated in irregular/paced rhythm confounders.

---

## How to Run

Run all commands from the project root (`/Users/pavanvanish/Documents/Cardiac-AI`) using the `.venv` Python environment (`Python 3.9`, `torch 2.8.0`, `scikit-learn 1.6.1`, `wfdb 4.3.1`, `numpy 2.0.2`, `pandas 2.3.3`).

### 1. Launch the Local Research Inspection UI (Recommended)

```bash
# Quick self-check (verifies frozen ResNet1D checkpoint & sample inference)
.venv/bin/python app.py --check

# Start the local web server
.venv/bin/python app.py
```

Then open **http://127.0.0.1:8765** in your browser to inspect Fold 9 ECGs, `p(AFIB)` predictions, 1D Grad-CAM overlays, and lead-occlusion sensitivity.

### 2. Run Explainability Plots (1D Grad-CAM & Lead Occlusion)

```bash
.venv/bin/python explain_resnet1d.py
```

Saves representative TP, FP, FN, and TN attribution plots and `explainability_summary.json` to `data/experiments/explainability_v1/`.

### 3. Reproduce Data Checks, Training & Validation

```bash
# Regenerate manifest & verify 0 patient overlap across splits
.venv/bin/python prepare_model_manifest.py

# Train & validate on folds 1-8 (train) and fold 9 (validation)
.venv/bin/python train_logistic_baseline.py
.venv/bin/python train_cnn1d_baseline.py
.venv/bin/python train_resnet1d_baseline.py

# Generate Fold 9 calibration curves, PR/ROC curves, and subgroup checks
.venv/bin/python analyze_fold9_validation.py

# Run frozen evaluation on Fold 10 (already completed once for v1)
.venv/bin/python evaluate_fold10_final.py
```

---

## Key Project Files

- [app.py](file:///Users/pavanvanish/Documents/Cardiac-AI/app.py) — Local research-only ECG inspection web app
- [train_resnet1d_baseline.py](file:///Users/pavanvanish/Documents/Cardiac-AI/train_resnet1d_baseline.py) — Primary `ResNet1D` training & Fold 9 validation
- [explain_resnet1d.py](file:///Users/pavanvanish/Documents/Cardiac-AI/explain_resnet1d.py) — 1D Grad-CAM & lead occlusion attribution
- [evaluate_fold10_final.py](file:///Users/pavanvanish/Documents/Cardiac-AI/evaluate_fold10_final.py) — Held-out Fold 10 evaluation with 95% bootstrap CIs
- [EXPERIMENT_PROTOCOL.md](file:///Users/pavanvanish/Documents/Cardiac-AI/EXPERIMENT_PROTOCOL.md) — Protocol & audit trail of implementation deviations
- [PROJECT_SUMMARY.md](file:///Users/pavanvanish/Documents/Cardiac-AI/PROJECT_SUMMARY.md) — Full reconciled results, patient-level CIs, and limitations
- [configs/baseline_v1.yaml](file:///Users/pavanvanish/Documents/Cardiac-AI/configs/baseline_v1.yaml) — Frozen v1 model and training configuration

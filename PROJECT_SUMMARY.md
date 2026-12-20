# CardioSense — Final Research Summary

**Status:** Completed & Audited (Research-Only Prototype; **Not Clinically Validated**)  
**Dataset:** PTB-XL 1.0.3 (`21,799` 12-lead ECGs, `18,869` patients, `100 Hz`, `10 s` = `1000 × 12` samples, raw mV)  
**Task:** Binary detection of `AFIB` presence in PTB-XL SCP codes (positive) vs. no `AFIB` annotation (negative; not necessarily healthy).

## 1. Split & Data Integrity
- **Train (Folds 1–8):** `17,418` records (`15,023` patients), `0` failed loads.
- **Validation (Fold 9):** `2,183` records (`1,942` patients; `151` positive, prevalence `0.0692`), `0` failed loads.
- **Held-Out Test (Fold 10):** `2,198` records (`1,904` patients; `152` positive, prevalence `0.0692`), `0` failed loads.
- **Patient overlap across train / validation / test:** `0`. Raw waveform files preserved without filtering, clipping, or quality-flag exclusions.
- **Manifest:** Post-download [ptbxl_afib_model_manifest.csv](file:///Users/pavanvanish/Documents/Cardiac-AI/data/quality_reports/ptbxl_afib_model_manifest.csv) confirms `0` missing `.hea`/`.dat` pairs across all `21,799` records (pre-download snapshot preserved as `ptbxl_afib_model_manifest_pre_download_snapshot.csv`).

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
Frozen models and Fold-9 thresholds evaluated once on Fold 10 (`2,198` records across `1,904` unique patients; `152` positive / `2,046` negative; prevalence `0.0692`).  
*Note on uncertainty:* `fold10_final_evaluation/metrics.json` reports `1,000`-resample **record-level** 95% bootstrap CIs; because patients can have multiple ECGs, **patient-level cluster bootstrap** 95% CIs (`1,000` resamples over the `1,904` unique patients, `seed=42`) were also computed from the immutable `fold10_predictions_*.csv` files and saved in [patient_level_bootstrap_cis.json](file:///Users/pavanvanish/Documents/Cardiac-AI/data/experiments/fold10_final_evaluation/patient_level_bootstrap_cis.json).

| Model (Role) | Threshold | AUROC (Patient 95% CI) | AUPRC (Patient 95% CI) | Sensitivity (Patient 95% CI) | Specificity (Patient 95% CI) | Precision | F1 | Brier | TN / FP / FN / TP |
|---|---:|---|---|---|---|---:|---:|---:|---|
| **ResNet1D (`none`)** *(primary)* | `0.0252` | **0.9778** (0.9594–0.9910) | **0.8866** (0.8390–0.9263) | **0.9605** (0.9231–0.9876) | 0.9242 (0.9128–0.9362) | 0.4850 | 0.6446 | 0.0198 | 1891 / 155 / 6 / 146 |
| CompactCNN1D (`none`) *(benchmark)* | `0.0183` | 0.9777 (0.9611–0.9898) | 0.8773 (0.8304–0.9222) | 0.9474 (0.9041–0.9799) | **0.9330** (0.9228–0.9444) | **0.5125** | **0.6651** | **0.0189** | 1909 / 137 / 8 / 144 |
| Logistic (`none`) *(benchmark)* | `0.1235` | 0.7384 (0.6897–0.7820) | 0.2121 (0.1572–0.2863) | 0.4145 (0.3305–0.5000) | 0.9037 (0.8907–0.9167) | 0.2423 | 0.3058 | 0.0603 | 1849 / 197 / 89 / 63 |

## 4. Scientific Interpretation, False-Positive Burden & Limitations
- **Task scope:** Detects PTB-XL `AFIB` SCP annotations only; negative records are *not* necessarily healthy controls. Possible annotation noise in PTB-XL and repeated recordings per patient (`21,799` ECGs across `18,869` patients) limit generalizability.
- **False-positive burden:** At the low AFIB prevalence (`6.92%`) and Fold-9 operating threshold (`0.0252`), `ResNet1D (none)` achieved `96.05%` sensitivity (`146/152`, `6` FN) and `92.42%` specificity (`1,891/2,046`), producing **`155` false positives** and **`48.50%` precision** (`146 / 301` positive predictions).
- **Exploratory analyses:** Fold 9 calibration, subgroup checks (`fold9_subgroup_analysis.csv` — showing lower specificity in rhythm/irregularity confounders such as `AFLT`, `PACE`, `PVC`, `SBRAD`, `PAC` and `pacemaker`/`baseline_drift` flags), and 1D Grad-CAM / occlusion (`explain_resnet1d.py`) are exploratory only and not causal or clinical proof.
- **Next research phase:** Fold 10 is spent for v1. Any model, preprocessing, or threshold changes require an independent external 12-lead ECG cohort (e.g., CPSC 2018 or Chapman-Shaoxing) for an unbiased final evaluation.

## 5. Research UI
- **Research-Only Local Web Inspector:** Run `.venv/bin/python app.py` and open `http://127.0.0.1:8765`. Uses the frozen `ResNet1D (none)` checkpoint, validates `(1000, 12)` shape, `100 Hz` rate, `mV` units, case-insensitive lead order, and finiteness, and displays explicit non-clinical limitations.

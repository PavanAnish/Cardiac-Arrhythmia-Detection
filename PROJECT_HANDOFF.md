# CardioSense Project Handoff

Updated: 2026-12-20

## Continuation prompt

You are continuing **CardioSense**, an explainable deep-learning research prototype for detecting an AFIB annotation in 12-lead ECGs from PTB-XL 1.0.3. Continue from the actual state below; do not restart completed audits or invent results.

**Research target:** classify whether the PTB-XL SCP codes for an ECG include `AFIB` (positive) versus no AFIB annotation (negative). The negative group is not necessarily healthy. This is research only, not a clinically validated diagnostic system.

**Scientific constraints:** use official patient-level folds 1–8 for training, 9 for validation, and 10 for one final held-out test. Do not tune on fold 10. Keep patients within their official split. Preserve the raw signal files. Do not remove, clip, repair, or filter records based on quality flags without a documented and validated rationale. Never invent statistics or model results.

## Project location and environment

Workspace: `/Users/pavanvanish/Documents/Cardiac-AI`  
Python environment: `.venv`  
Dependencies reported installed by the user: scikit-learn 1.6.1 and PyTorch 2.8.0. Earlier data tooling in the environment includes NumPy, pandas, WFDB, SciPy, and Matplotlib.

Run project scripts from the workspace root, for example:

```bash
.venv/bin/python script_name.py
```

## Goal / planned research stages

1. Establish a reproducible AFIB annotation detection benchmark with patient-level splits.
2. Compare an engineered-feature logistic regression baseline with raw 12-lead 1D-CNN and ResNet1D models.
3. Evaluate AUROC, AUPRC, sensitivity, specificity, precision, F1, confusion matrix, calibration, and threshold-dependent performance.
4. Select model/checkpoint and an operating threshold on fold 9 only. The currently agreed rule is maximize sensitivity subject to validation specificity >= 0.90; if no threshold meets it, use the documented fallback in the protocol.
5. Evaluate fold 10 once after the pipeline is fixed.
6. Explore explainability and co-label/quality subgroups cautiously after the baseline models.
7. Only after experimental validation, consider a research software interface with clear limitations.

## Completed work and verified facts

- Dataset: PTB-XL 1.0.3, 21,799 ECGs, 18,869 patients, metadata and official folds inspected.
- AFIB-labeled ECG count reported in the completed audit: 1,514 overall.
- Official split: train folds 1–8 (17,418 records), validation fold 9 (2,183), test fold 10 (2,198). Fold 10 waveforms have not been intentionally loaded for model development.
- Patient overlap across train, validation, and test: zero, checked in the metadata manifest.
- Training waveforms: all 17,418 fold 1–8 100 Hz record files downloaded and quality-audited. The saved audit reports all finite.
- Validation waveforms: user reports all 2,183 fold 9 records passed shape `(1000, 12)`, 100 Hz, and finite checks, with zero errors.
- A 200-record balanced pilot was preprocessed and inspected. Extreme amplitudes and baseline drift exist; original signals have been preserved.
- Exploratory full-training quality flags: peaks >5 mV: 205 negative / 30 positive; drift candidates: 934 negative / 97 positive; abrupt-step candidates: 12 negative / 8 positive. These are candidate review flags only, not artifact determinations or exclusion criteria.
- Example plots were visually reviewed. Patterns include one-off large excursions, startup transients, gradual baseline movement, and recurring tall deflections, showing that simple thresholds must not drive exclusions.

## Key project files

- `EXPERIMENT_PROTOCOL.md` — protocol, split, metrics, validation threshold rule, test discipline.
- `configs/baseline_v1.yaml` — proposed baseline configuration.
- `prepare_model_manifest.py` — creates and checks metadata manifest.
- `data/quality_reports/ptbxl_afib_model_manifest.csv` — full 21,799-record manifest with split, label, paths, quality metadata, and file presence at time of creation.
- `audit_train_signal_quality.py` — resumable fold 1–8 quality audit script.
- `data/quality_reports/train_folds_1_8_quality_flags.csv` — complete training quality audit output.
- `prepare_validation_waveforms.py` — fold 9 download/validation script.
- `data/quality_reports/fold9_waveform_validation.csv` — user-reported successful fold 9 validation report.
- `train_logistic_baseline.py` — attempted first baseline implementation; currently blocked by loader bug and has not produced model results.

## Exact current blocker — handle first

The first logistic regression baseline has **not** trained. `train_logistic_baseline.py` was run twice. First, a wrong waveform path was corrected from `data/<filename>` to `data/waveforms/<filename>`. After correction, all 17,418 train records still failed, and the script raised at its fail-fast guard before model fitting. The failure file is:

```text
data/experiments/logistic_baseline_v1/train_failures.csv
```

Inspect the first rows and check the actual path convention. Metadata `filename_lr` values are like `records100/00000/00001_lr`; waveform files were observed at `data/waveforms/records100/...`. Note that `wfdb.rdsamp` commonly expects the record base path without extension. Also inspect any `sig_name` mismatch: headers may use a different spelling/case/order than the exact `LEADS` list. Do not assume all rows failed for the same reason; read the error column. Correct loader path/order validation using one known local ECG and then rerun. The script currently writes a failure report and stops if any failures exist; preserve that fail-fast behavior while fixing the cause. Once fixed, fit on folds 1–8, validate on fold 9 only, and save metrics/predictions under `data/experiments/logistic_baseline_v1/`.

Potential issue visible in code: `train_logistic_baseline.py` uses `row.label` after iterating `itertuples`; `label` may collide with a namedtuple attribute or pandas renaming behavior. Inspect and verify the first successfully loaded row rather than assuming.

## Baseline plan recorded so far

`configs/baseline_v1.yaml` specifies:

- Logistic Regression features: per-lead mean, std, min, max, RMS, absolute Q95, absolute Q99; `StandardScaler` fit on training only; `C=1`; max iterations 2000.
- Compare unweighted versus positive-class weight `N_negative / N_positive`, computed from training labels only.
- CNN next: compact 1D-CNN, channels [32, 64, 128], kernels [15, 9, 5], max pooling by 2, adaptive average pooling, dropout 0.30, AdamW LR 0.001, weight decay 0.0001, batch 64, max 50 epochs, early stopping patience 8, select by validation AUPRC, BCE-with-logits.
- Raw mV signals, no initial filter or normalization.
- Seed 42.
- Validation threshold: maximize sensitivity subject to specificity >= 0.90; threshold is validation-derived.

These are starting settings, not results. If changing them, document the reason and do not use fold 10 to choose settings.

## Immediate continuation instructions

1. Inspect `data/experiments/logistic_baseline_v1/train_failures.csv` and the waveform paths/header metadata.
2. Fix and verify the loader on a known ECG ID (e.g. ECG 1 if local) and ensure expected 100 Hz, `(1000,12)`, finite data and correctly interpreted lead order.
3. Run the logistic baseline on the full training set and fold 9. Save a run record, validation predictions, threshold, and metrics. If full-set results are expensive or failures occur, report actual progress and errors; do not manufacture completion.
4. Only after the logistic baseline completes, implement/train the CNN on the same splits and input convention.
5. Keep fold 10 unused until all validation decisions are fixed.

## Do not repeat

Do not redo the initial dataset audit, pilot, waveform viewing, complete fold 1–8 quality audit, or fold 9 download/validation. Do not claim any model performance yet: no model has successfully trained.

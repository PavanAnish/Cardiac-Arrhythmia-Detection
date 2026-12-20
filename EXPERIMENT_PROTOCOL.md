# CardioSense AFIB Annotation Detection — Experiment Protocol

**Status:** Pre-modeling plan, 2026-12-20  
**Dataset:** PTB-XL 1.0.3, 100 Hz 10-second recordings  
**Purpose:** Research prototype for detecting an AFIB annotation; not a clinical diagnostic system.

## 1. Task and cohort

- Binary target: `1` when `AFIB` is present in the record's SCP codes; otherwise `0`.
- The negative class means *no AFIB annotation*, not healthy or normal.
- Input: 12 leads, 1,000 samples per lead at 100 Hz. Keep a consistent lead order: I, II, III, aVR, aVL, aVF, V1–V6.
- Use official patient-level folds: folds 1–8 train, fold 9 validation, fold 10 final test. Do not reassign records or patients.
- Current metadata manifest has 21,799 unique ECG IDs and reports zero patient overlap across these splits. Re-run that validation before training.

## 2. Data integrity and quality

- Use the raw WFDB 100 Hz signals as the first baseline input. Do not clip, remove, or repair records based on exploratory quality flags.
- Before each split is loaded, verify exactly 1,000 × 12 samples, 100 Hz, finite values, and expected lead order. Save a failed-record report; do not silently omit failures.
- Keep exploratory peak, drift, and step flags as metadata for later subgroup analysis. They are not exclusion criteria.
- Keep all repeated recordings from a patient within the official fold. Do not use record-level random splits.
- The full train and validation waveforms have been audited for loading. Fold 10 is to remain unopened until protocol and model selection are complete.

## 3. Preprocessing baseline

- Initial baseline uses unfiltered, unnormalized physical-unit signals (mV) in the documented lead order.
- Do not estimate normalization statistics from validation or test. If scale normalization is later evaluated, compute parameters from training data only and apply them unchanged to validation/test.
- Any filter or alternate normalization is a separately named experiment, with settings and rationale recorded. Compare against the raw baseline using validation only; preserve raw source files.

## 4. Models and training

1. Establish a simple transparent benchmark using engineered beat/rhythm and summary features with regularized logistic regression. Do not flatten raw ECG into logistic regression.
2. Train a compact 1D-CNN on the 12 × 1,000 input as the first raw-waveform model.
3. Evaluate a ResNet1D only after the initial CNN pipeline and checks are stable.

- Use binary cross-entropy with logits. Compare unweighted loss against a positive-class weight derived only from the training labels (`N_negative / N_positive`). Report which setting is selected.
- Use a fixed random seed and deterministic settings where supported; record package versions, seed, epoch count, optimizer, learning rate, batch size, and checkpoint rule in each run log.
- Keep patient identity out of model inputs. Do not use metadata fields that encode labels or post-diagnosis text.
- Select checkpoints and model settings using fold 9 only. No tuning based on fold 10.

## 5. Validation and operating point

- Primary ranking metrics: AUROC and AUPRC. Report AUPRC alongside AFIB prevalence.
- Also report sensitivity/recall, specificity, precision, F1, and confusion matrix.
- Choose one operating threshold on fold 9 by maximizing sensitivity subject to specificity ≥ 0.90. If no threshold reaches the constraint, choose the threshold with highest specificity among those attaining the maximum validation sensitivity and state that the constraint failed. Record the chosen threshold before test evaluation.
- Report calibration (Brier score and reliability plot) and threshold curves on validation. Do not infer calibration from accuracy.
- Summarize subgroup results by quality-flag status and relevant co-labels as exploratory analyses, with sample counts and uncertainty; do not interpret them as causal effects.

## 6. Final test

- After model, preprocessing, checkpoint, and threshold are fixed, load fold 10 once for final evaluation.
- Apply the frozen pipeline and validation-selected threshold. Report all metrics, confusion matrix, confidence intervals where practical, and record/patient counts.
- Do not revise the model based on test results. Any subsequent change starts a new experiment and requires a new independent test cohort for an unbiased final claim.

## 7. Required run record

For every experiment save: run ID, date, code revision, data manifest version, split counts, preprocessing, model architecture, hyperparameters, seed, class-weight choice, selected epoch, validation metrics, selected threshold/rule, and artifacts. Clearly label all results as research-only and not clinical validation.

## 8. Open implementation choices

Before the first training run, record the actual optimizer, learning rate, batch size, maximum epochs, early-stopping patience, and feature definitions for the classical baseline in a run configuration. These are implementation settings and must be fixed without looking at fold 10.

## 9. Audit Trail & Implementation Deviations (2026-12-20)

The sections above preserve the original pre-modeling protocol verbatim. The following implementation details and deviations occurred during execution and are recorded here for transparency:

1. **Case-insensitive lead-name validation:** PTB-XL WFDB `.hea` files use uppercase `AVR`, `AVL`, `AVF` rather than `aVR`, `aVL`, `aVF`. `train_logistic_baseline.py`, `train_cnn1d_baseline.py`, `train_resnet1d_baseline.py`, and `evaluate_fold10_final.py` validate lead order case-insensitively against `[I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6]`.
2. **CompactCNN1D BatchNorm1d:** `train_cnn1d_baseline.py` included `BatchNorm1d` after each `Conv1d` layer (before `ReLU` and `MaxPool1d(2)`) to stabilize activations on raw unnormalized mV inputs; `configs/baseline_v1.yaml` originally omitted `batch_norm`.
3. **ResNet1D specification:** `train_resnet1d_baseline.py` used a `Conv1d(12→32, k=15)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)` stem, 3 residual stages (`[32, 64, 128]`, 2 `BasicBlock1D`s per stage, `k=7`), `AdaptiveAvgPool1d(1)`, `Dropout(0.30)`, and the same optimizer/early-stopping settings as `CompactCNN1D`.
4. **Primary model designation:** After fold 9 validation, calibration, and subgroup analyses (and prior to loading fold 10), `ResNet1D (none)` at frozen fold-9 threshold `0.02517923340201378` was designated primary, with `CompactCNN1D (none)` and `Logistic (none)` evaluated on fold 10 as frozen benchmarks.
5. **Logistic baseline refit for fold 10:** `train_logistic_baseline.py` did not serialize a `.pkl` pipeline, so `evaluate_fold10_final.py` refit the identical deterministic pipeline (`SEED=42`, `SimpleImputer(median)` + `StandardScaler` + `LogisticRegression(C=1.0, max_iter=2000)`) on folds 1–8 in `float64` and applied the frozen fold-9 threshold (`0.12345696742902473`) to fold 10.
6. **Bootstrap uncertainty unit:** `fold10_final_evaluation/metrics.json` recorded 1,000-resample *record-level* bootstrap 95% CIs. Because fold 10 has `2,198` records across `1,904` unique patients, *patient-level* cluster bootstrap 95% CIs were computed separately from the immutable `fold10_predictions_*.csv` files and saved in `fold10_final_evaluation/patient_level_bootstrap_cis.json`.
7. **Manifest snapshot:** `ptbxl_afib_model_manifest.csv` was originally generated before folds 9–10 were downloaded (preserved as `ptbxl_afib_model_manifest_pre_download_snapshot.csv`) and regenerated post-download (`0` missing waveform pairs).
8. **Fold 10 status:** Fold 10 has now been evaluated once for this v1 experiment. Any future model, preprocessing, or threshold changes require an independent external test cohort for an unbiased final claim.

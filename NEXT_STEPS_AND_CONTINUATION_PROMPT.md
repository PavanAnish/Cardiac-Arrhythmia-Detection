# CardioSense — Next Steps and Continuation Prompt

Updated: 2026-12-20

## Prioritized next steps

### 1. Reconcile protocol and actual runs

- Compare `EXPERIMENT_PROTOCOL.md` and `configs/baseline_v1.yaml` with the training/evaluation scripts and saved metrics.
- Confirm how each model's checkpoint and validation threshold were selected, and that threshold selection used fold 9 only.
- Confirm which model was designated primary, and document when that decision was made relative to the fold 10 evaluation.
- Correct the protocol/config/docs to describe what actually ran. Preserve an audit trail; do not rewrite the protocol as though later decisions were preregistered.

### 2. Make the data-state record consistent

- The manifest currently records zero local waveform files for folds 9–10, while later reports say fold 9 and fold 10 were downloaded and validated.
- Regenerate or version the manifest after downloads, or clearly label the old file as a snapshot from before downloads.
- Verify all split counts, labels, patient counts, patient separation, waveform coverage, and load checks from the actual current files. Avoid reading fold 10 again unless needed for a concrete integrity issue; its test results have already been generated.

### 3. Verify reported results against artifacts

- Reconcile `PROJECT_SUMMARY.md` values with `metrics.json`, prediction CSVs, calibration reports, and saved checkpoints for all three models.
- Confirm confidence intervals were computed with the documented resampling unit. Since records from a patient may repeat, prefer patient-level bootstrap for uncertainty, or clearly state if record-level bootstrap was used and its limitation.
- Check that reported threshold metrics correspond to the saved fold-9 threshold applied unchanged to fold 10.
- Confirm confusion matrices, test counts, class prevalence, and calibration values agree everywhere.
- Keep fold 10 sealed for model selection: do not change models, preprocessing, thresholds, or claims to improve test results.

### 4. Improve reproducibility

- Record code revision/hash, exact command, environment/package versions, data manifest version, seed, model/checkpoint, and run timestamps.
- Save training histories and configuration alongside each run; keep immutable copies of final checkpoints and evaluation outputs.
- Add a concise README with setup and commands for data checks, training, validation analysis, explainability, and app launch.
- Ensure scripts fail clearly on missing or mismatched records and never silently skip records.

### 5. Review scientific interpretation

- Describe this as PTB-XL AFIB annotation detection, not general AFIB diagnosis or healthy-vs-diseased classification.
- Treat quality-flag, co-label, subgroup, calibration, and explainability analyses as exploratory. Include sample counts and uncertainty and avoid causal or clinical claims.
- State dataset and cohort limitations, possible annotation noise, repeated patient records, prevalence, and the model's intended research-only use.
- Explain the false-positive burden: for the saved primary test result, specificity, precision, and confusion counts should be presented alongside sensitivity and AUPRC.

### 6. Decide next research phase without reusing the test set

- If changes are purely documentation/reproducibility fixes, use saved test results unchanged.
- If changing the model, features, preprocessing, threshold rule, or training choices based on fold 10, those results become exploratory. Obtain a new independent external test cohort for an unbiased final evaluation.
- If no new cohort is available, keep the current model frozen and limit work to transparent reporting, subgroup uncertainty, explainability review, and software usability.

### 7. Software prototype readiness

- Review `app.py` for safe input validation, explicit research-only presentation, and handling of signal units, sampling frequency, lead names/order, missing leads, and malformed files.
- Verify the app uses the same frozen preprocessing and checkpoint as the reported primary model.
- Clearly separate model confidence/probability from clinical certainty and display appropriate limitations.

## Continuation prompt for another model

You are continuing the CardioSense project in `/Users/pavanvanish/Documents/Cardiac-AI`. First inspect the current repository and saved artifacts; the earlier handoff is stale because modeling, final test evaluation, explainability, and an app have since been added. Do not redo completed analyses or claim success without checking the actual files.

### Goal

CardioSense is a research prototype for detecting the presence of an AFIB SCP annotation in PTB-XL 1.0.3 12-lead ECGs. A negative means no AFIB annotation, not a healthy ECG. It is not clinically validated.

### Current known state

- Dataset has 21,799 ECGs; official folds are train 1–8, validation 9, test 10.
- The metadata manifest reports zero patient overlap across splits.
- Saved quality audit covers 17,418 training records; saved fold 9 validation report covers 2,183 records.
- Logistic regression, CompactCNN1D, and ResNet1D training outputs exist under `data/experiments/`.
- Fold 10 final evaluation outputs exist under `data/experiments/fold10_final_evaluation/`. **Fold 10 has already been used. Do not tune anything against it or present it as untouched.**
- The existing `PROJECT_SUMMARY.md` names unweighted ResNet1D as primary and reports test AUROC 0.9778, AUPRC 0.8866, sensitivity 0.9605, specificity 0.9242, precision 0.4850, F1 0.6446, and confusion counts TN 1891 / FP 155 / FN 6 / TP 146. These values must be checked against artifacts before reuse.
- The saved project protocol and manifest may predate actual training/test downloads or run choices. Reconcile them with scripts and outputs rather than assuming they are current.
- Quality flags are exploratory metadata only; preserve raw signals and do not use flags as automatic exclusion/correction criteria.

### Work to do first

1. Inspect actual scripts, config, metrics JSON files, prediction files, histories, and summary. Identify inconsistencies.
2. Verify the manifest's stale waveform-presence fields against current data state without unnecessarily re-evaluating fold 10 waveforms.
3. Audit that validation thresholds/checkpoint choices came from fold 9 and saved thresholds were applied unchanged to fold 10. Do not perform new test-based tuning.
4. Verify metric and confusion-matrix arithmetic. Check whether bootstrap confidence intervals resampled records or patients; document the unit and caveat or compute an appropriate patient-level uncertainty analysis only if it does not change model choices.
5. Update project docs to distinguish facts, exploratory analyses, and limitations. Preserve historical protocol intent and note deviations.
6. Review the app against the frozen reported model/preprocessing. Do not overstate confidence as clinical certainty.
7. Recommend whether the next phase is reporting/software cleanup or an independent external validation. Any model changes informed by fold 10 need a new independent test cohort.

### Research integrity rules

- Never invent statistics, model outputs, or completed steps.
- Keep patient-level separation and state record counts plus patient counts.
- Do not change model or threshold based on fold 10.
- Report the false-positive burden alongside sensitivity; dataset prevalence is low.
- Explainability and subgroup findings are exploratory, not clinical proof.
- Do not claim clinical performance or clinical validation from PTB-XL alone.

### Key files

- `PROJECT_SUMMARY.md`
- `PROJECT_HANDOFF.md`
- `EXPERIMENT_PROTOCOL.md`
- `configs/baseline_v1.yaml`
- `prepare_model_manifest.py`
- `data/quality_reports/ptbxl_afib_model_manifest.csv`
- `data/quality_reports/train_folds_1_8_quality_flags.csv`
- `data/quality_reports/fold9_waveform_validation.csv`
- `data/experiments/logistic_baseline_v1/metrics.json`
- `data/experiments/cnn1d_baseline_v1/metrics.json`
- `data/experiments/resnet1d_baseline_v1/metrics.json`
- `data/experiments/fold10_final_evaluation/metrics.json`
- `data/experiments/fold9_validation_analysis/`
- `data/experiments/explainability_v1/`
- `train_logistic_baseline.py`, `train_cnn1d_baseline.py`, `train_resnet1d_baseline.py`, `evaluate_fold10_final.py`, `explain_resnet1d.py`, `app.py`

# CardioSense

Research-only prototype for detecting whether a 12-lead ECG in **PTB-XL 1.0.3** (`100 Hz`, `10 s`, raw mV) carries an `AFIB` SCP annotation. **Not a clinically validated diagnostic system.**

## Environment
- Python virtual environment: `.venv` (tested with `numpy 2.0.2`, `pandas 2.3.3`, `scikit-learn 1.6.1`, `torch 2.8.0`, `wfdb 4.3.1`).
- Run all commands from the workspace root (`/Users/pavanvanish/Documents/Cardiac-AI`).

## Reproducible Commands

```bash
# 1. Regenerate metadata manifest & verify patient-level split separation
.venv/bin/python prepare_model_manifest.py

# 2. Train & validate models (folds 1-8 train, fold 9 validation only)
.venv/bin/python train_logistic_baseline.py
.venv/bin/python train_cnn1d_baseline.py
.venv/bin/python train_resnet1d_baseline.py

# 3. Fold 9 calibration, threshold curves, and exploratory subgroup checks
.venv/bin/python analyze_fold9_validation.py

# 4. One-time held-out fold 10 evaluation (fold 10 is now spent for v1)
.venv/bin/python evaluate_fold10_final.py

# 5. Exploratory 1D Grad-CAM & lead occlusion on fold 9 examples
.venv/bin/python explain_resnet1d.py

# 6. Launch local research-only ECG inspection UI (http://127.0.0.1:8765)
.venv/bin/python app.py --check
.venv/bin/python app.py
```

## Key Documentation
- [EXPERIMENT_PROTOCOL.md](file:///Users/pavanvanish/Documents/Cardiac-AI/EXPERIMENT_PROTOCOL.md) — Pre-modeling protocol + dated audit trail of implementation deviations.
- [configs/baseline_v1.yaml](file:///Users/pavanvanish/Documents/Cardiac-AI/configs/baseline_v1.yaml) — Frozen v1 model and training configuration.
- [PROJECT_SUMMARY.md](file:///Users/pavanvanish/Documents/Cardiac-AI/PROJECT_SUMMARY.md) — Reconciled results, patient-level CIs, false-positive burden, and limitations.

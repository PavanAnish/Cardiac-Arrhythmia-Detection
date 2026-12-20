"""Train the engineered-feature logistic baseline using folds 1-8/9 only."""
import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import wfdb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("data")
OUT = ROOT / "experiments" / "logistic_baseline_v1"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_LEADS_UPPER = [lead.upper() for lead in LEADS]
SEED = 42

db = pd.read_csv(ROOT / "ptbxl_database.csv")
db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
db["label"] = db["scp_codes"].apply(lambda c: int("AFIB" in c))
train = db[db.strat_fold <= 8].copy()
val = db[db.strat_fold == 9].copy()

def features(signal):
    # signal shape: samples x leads. All features are calculated per record.
    return np.concatenate([
        np.mean(signal, axis=0), np.std(signal, axis=0),
        np.min(signal, axis=0), np.max(signal, axis=0),
        np.sqrt(np.mean(signal ** 2, axis=0)),
        np.percentile(np.abs(signal), 95, axis=0),
        np.percentile(np.abs(signal), 99, axis=0),
    ]).astype(np.float32)

def load_split(frame, name):
    X, y, ids, patients = [], [], [], []
    failures = []
    for n, row in enumerate(frame.itertuples(index=False), 1):
        try:
            sig, meta = wfdb.rdsamp(str(ROOT / "waveforms" / row.filename_lr))
            if sig.shape != (1000, 12) or meta["fs"] != 100:
                raise ValueError(f"shape/rate {sig.shape}/{meta['fs']}")
            if [s.strip().upper() for s in meta["sig_name"]] != EXPECTED_LEADS_UPPER:
                raise ValueError(f"lead-order mismatch: {meta['sig_name']}")
            if not np.isfinite(sig).all():
                raise ValueError("nonfinite signal")
            X.append(features(sig)); y.append(row.label)
            ids.append(row.ecg_id); patients.append(row.patient_id)
        except Exception as exc:
            failures.append((row.ecg_id, str(exc)))
        if n % 500 == 0:
            print(f"{name}: {n}/{len(frame)}", flush=True)
    failure_path = OUT / f"{name}_failures.csv"
    if failures:
        pd.DataFrame(failures, columns=["ecg_id", "error"]).to_csv(failure_path, index=False)
        raise RuntimeError(f"{len(failures)} {name} records failed; see failure report")
    if failure_path.exists():
        failure_path.unlink()
    return np.stack(X), np.asarray(y), np.asarray(ids), np.asarray(patients)

print("Loading training folds 1-8 and validation fold 9; fold 10 is not accessed.")
X_train, y_train, id_train, patient_train = load_split(train, "train")
X_val, y_val, id_val, patient_val = load_split(val, "validation")
if set(patient_train) & set(patient_val):
    raise RuntimeError("Patient overlap between training and validation")

results = []
for weighting in (None, "balanced_ratio"):
    cw = None if weighting is None else {0: 1.0, 1: float((y_train == 0).sum() / (y_train == 1).sum())}
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=2000, random_state=SEED,
                                             class_weight=cw))
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_val)[:, 1]
    thresholds = np.unique(np.r_[0.0, prob, 1.0])
    candidates = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        if specificity >= 0.90:
            candidates.append((sensitivity, specificity, float(t), pred))
    if candidates:
        sensitivity, specificity, threshold, pred = max(candidates, key=lambda z: (z[0], z[1], z[2]))
        constraint_met = True
    else:
        # As preregistered: among max-sensitivity thresholds, choose highest specificity.
        stats = []
        for t in thresholds:
            p = (prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, p, labels=[0, 1]).ravel()
            stats.append((tp / (tp + fn), tn / (tn + fp), float(t), p))
        sensitivity, specificity, threshold, pred = max(stats, key=lambda z: (z[0], z[1], z[2]))
        constraint_met = False
    tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
    result = {
        "class_weight": weighting or "none", "positive_weight": cw[1] if cw else 1.0,
        "threshold": threshold, "specificity_constraint_met": constraint_met,
        "validation_auroc": float(roc_auc_score(y_val, prob)),
        "validation_auprc": float(average_precision_score(y_val, prob)),
        "sensitivity": float(recall_score(y_val, pred, zero_division=0)),
        "specificity": float(specificity), "precision": float(precision_score(y_val, pred, zero_division=0)),
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_val, prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    results.append(result)
    pd.DataFrame({"ecg_id": id_val, "patient_id": patient_val, "label": y_val, "probability": prob}).to_csv(
        OUT / f"validation_predictions_{result['class_weight']}.csv", index=False)

payload = {
    "run_id": "logistic_baseline_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "research_disclaimer": "Research-only prototype; not a clinically validated diagnostic system.",
    "seed": SEED,
    "feature_definition": "per-lead mean,std,min,max,RMS,abs-Q95,abs-Q99",
    "preprocessing": "raw_mV_unfiltered_unnormalized",
    "sampling_rate_hz": 100,
    "samples_per_record": 1000,
    "lead_order": LEADS,
    "hyperparameters": {"imputer": "median", "scaler": "StandardScaler", "C": 1.0, "max_iter": 2000},
    "package_versions": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "wfdb": wfdb.__version__,
    },
    "train_records": len(y_train),
    "validation_records": len(y_val),
    "train_patients": len(np.unique(patient_train)),
    "validation_patients": len(np.unique(patient_val)),
    "validation_prevalence": float(y_val.mean()),
    "threshold_rule": "maximize_sensitivity_subject_to_specificity_at_least_0.90_on_fold_9",
    "results": results,
}
(OUT / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))

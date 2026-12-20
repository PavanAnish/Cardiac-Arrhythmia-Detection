"""One-time final evaluation of frozen CardioSense models on held-out fold 10.

Applies frozen checkpoints/pipelines and validation-selected thresholds from fold 9.
No hyperparameter tuning or threshold selection is performed on fold 10.
"""
import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import wfdb

from train_cnn1d_baseline import CompactCNN1D
from train_resnet1d_baseline import ResNet1D


def extract_logistic_features(signal: np.ndarray) -> np.ndarray:
    return np.concatenate([
        np.mean(signal, axis=0), np.std(signal, axis=0),
        np.min(signal, axis=0), np.max(signal, axis=0),
        np.sqrt(np.mean(signal ** 2, axis=0)),
        np.percentile(np.abs(signal), 95, axis=0),
        np.percentile(np.abs(signal), 99, axis=0),
    ]).astype(np.float64)

ROOT = Path("data")
EXP = ROOT / "experiments"
OUT = EXP / "fold10_final_evaluation"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_LEADS_UPPER = [lead.upper() for lead in LEADS]
SEED = 42
N_BOOTSTRAP = 1000


def load_waveforms(frame: pd.DataFrame, name: str):
    signals, labels, ids, patients = [], [], [], []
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
            signals.append(sig.astype(np.float32))
            labels.append(row.label)
            ids.append(row.ecg_id)
            patients.append(row.patient_id)
        except Exception as exc:
            failures.append((row.ecg_id, str(exc)))
        if n % 1000 == 0:
            print(f"{name}: {n}/{len(frame)}", flush=True)
    if failures:
        pd.DataFrame(failures, columns=["ecg_id", "error"]).to_csv(OUT / f"{name}_failures.csv", index=False)
        raise RuntimeError(f"{len(failures)} {name} records failed")
    return np.stack(signals), np.asarray(labels, dtype=int), np.asarray(ids), np.asarray(patients)


def get_frozen_threshold(metrics_path: Path, class_weight: str = "none") -> float:
    data = json.loads(metrics_path.read_text())
    for r in data["results"]:
        if r["class_weight"] == class_weight:
            return float(r["threshold"])
    raise KeyError(f"{class_weight} not found in {metrics_path}")


def compute_ece(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(prob[mask].mean()))
    return float(ece)


def bootstrap_cis(y_true: np.ndarray, prob: np.ndarray, threshold: float, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    metrics_boot = {k: [] for k in ("auroc", "auprc", "sensitivity", "specificity", "precision", "f1", "brier")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pb = prob[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pred_b = (pb >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yb, pred_b, labels=[0, 1]).ravel()
        metrics_boot["auroc"].append(float(roc_auc_score(yb, pb)))
        metrics_boot["auprc"].append(float(average_precision_score(yb, pb)))
        metrics_boot["sensitivity"].append(float(tp / (tp + fn)) if (tp + fn) else 0.0)
        metrics_boot["specificity"].append(float(tn / (tn + fp)) if (tn + fp) else 0.0)
        metrics_boot["precision"].append(float(tp / (tp + fp)) if (tp + fp) else 0.0)
        metrics_boot["f1"].append(float(f1_score(yb, pred_b, zero_division=0)))
        metrics_boot["brier"].append(float(brier_score_loss(yb, pb)))
    cis = {}
    for k, vals in metrics_boot.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        cis[k] = [float(lo), float(hi)]
    return cis


def score_model(name: str, role: str, y_true: np.ndarray, prob: np.ndarray, threshold: float, id_test: np.ndarray, patient_test: np.ndarray, slug: str) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = float(recall_score(y_true, pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
    cis = bootstrap_cis(y_true, prob, threshold)
    pd.DataFrame({
        "ecg_id": id_test,
        "patient_id": patient_test,
        "label": y_true,
        "probability": prob,
        "predicted": pred,
    }).to_csv(OUT / f"fold10_predictions_{slug}.csv", index=False)
    return {
        "model": name,
        "role": role,
        "frozen_threshold": float(threshold),
        "auroc": float(roc_auc_score(y_true, prob)),
        "auprc": float(average_precision_score(y_true, prob)),
        "sensitivity": sens,
        "specificity": spec,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
        "ece_10bin": compute_ece(y_true, prob, n_bins=10),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "bootstrap_95_ci": cis,
    }


def predict_torch(model: torch.nn.Module, ckpt_path: Path, X_test_chw: np.ndarray, device: torch.device) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X_test_chw), 128):
            xb = torch.from_numpy(X_test_chw[start:start + 128]).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    db = pd.read_csv(ROOT / "ptbxl_database.csv")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    db["label"] = db["scp_codes"].apply(lambda c: int("AFIB" in c))

    train_df = db[db["strat_fold"] <= 8].copy()
    val_df = db[db["strat_fold"] == 9].copy()
    test_df = db[db["strat_fold"] == 10].copy()

    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])
    if (train_patients & test_patients) or (val_patients & test_patients):
        raise RuntimeError("Patient overlap detected with fold 10")

    print("Loading held-out fold 10 waveforms once...")
    X_test_sl, y_test, id_test, patient_test = load_waveforms(test_df, "test_fold10")
    X_test_chw = np.transpose(X_test_sl, (0, 2, 1)).copy()

    results = []

    # 1. Primary locked model: ResNet1D (none)
    thr_resnet = get_frozen_threshold(EXP / "resnet1d_baseline_v1" / "metrics.json", "none")
    prob_resnet = predict_torch(ResNet1D(), EXP / "resnet1d_baseline_v1" / "best_none.pt", X_test_chw, device)
    results.append(score_model("ResNet1D (none)", "primary_locked", y_test, prob_resnet, thr_resnet, id_test, patient_test, "resnet1d_none"))

    # 2. Frozen neural benchmark: CompactCNN1D (none)
    thr_cnn = get_frozen_threshold(EXP / "cnn1d_baseline_v1" / "metrics.json", "none")
    prob_cnn = predict_torch(CompactCNN1D(), EXP / "cnn1d_baseline_v1" / "best_none.pt", X_test_chw, device)
    results.append(score_model("CompactCNN1D (none)", "frozen_benchmark", y_test, prob_cnn, thr_cnn, id_test, patient_test, "cnn1d_none"))

    # 3. Frozen classical benchmark: Logistic (none) refit deterministically on folds 1-8
    print("Loading folds 1-8 for frozen Logistic (none) benchmark...")
    X_train_sl, y_train, _, _ = load_waveforms(train_df, "train_folds_1_8")
    X_train_feat = np.stack([extract_logistic_features(s) for s in X_train_sl]).astype(np.float64)
    X_test_feat = np.stack([extract_logistic_features(s) for s in X_test_sl]).astype(np.float64)
    lr_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=SEED, class_weight=None),
    )
    lr_pipe.fit(X_train_feat, y_train)
    prob_lr = lr_pipe.predict_proba(X_test_feat)[:, 1]
    thr_lr = get_frozen_threshold(EXP / "logistic_baseline_v1" / "metrics.json", "none")
    results.append(score_model("Logistic (none)", "frozen_benchmark", y_test, prob_lr, thr_lr, id_test, patient_test, "logistic_none"))

    payload = {
        "run_id": "fold10_final_evaluation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "research_disclaimer": "Research-only prototype; not a clinically validated diagnostic system.",
        "seed": SEED,
        "bootstrap_resamples": N_BOOTSTRAP,
        "test_records": int(len(y_test)),
        "test_patients": int(len(np.unique(patient_test))),
        "test_positive_count": int(y_test.sum()),
        "test_negative_count": int((y_test == 0).sum()),
        "test_prevalence": float(y_test.mean()),
        "patient_overlap_with_train_or_val": 0,
        "results": results,
    }
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("\n" + json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

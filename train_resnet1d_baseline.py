"""Train a 1D-ResNet baseline on raw 12-lead 100 Hz ECGs (folds 1-8/9 only)."""
import ast
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
import wfdb

ROOT = Path("data")
OUT = ROOT / "experiments" / "resnet1d_baseline_v1"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_LEADS_UPPER = [lead.upper() for lead in LEADS]
SEED = 42

STAGE_CHANNELS = [32, 64, 128]
STEM_KERNEL = 15
BLOCK_KERNEL = 7
DROPOUT = 0.30
LR = 0.001
WEIGHT_DECAY = 0.0001
BATCH_SIZE = 64
MAX_EPOCHS = 50
PATIENCE = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(frame: pd.DataFrame, name: str):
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
            signals.append(sig.T.astype(np.float32))
            labels.append(row.label)
            ids.append(row.ecg_id)
            patients.append(row.patient_id)
        except Exception as exc:
            failures.append((row.ecg_id, str(exc)))
        if n % 1000 == 0:
            print(f"{name}: {n}/{len(frame)}", flush=True)
    failure_path = OUT / f"{name}_failures.csv"
    if failures:
        pd.DataFrame(failures, columns=["ecg_id", "error"]).to_csv(failure_path, index=False)
        raise RuntimeError(f"{len(failures)} {name} records failed; see failure report")
    if failure_path.exists():
        failure_path.unlink()
    return (
        np.stack(signals),
        np.asarray(labels, dtype=np.float32),
        np.asarray(ids),
        np.asarray(patients),
    )


class BasicBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = BLOCK_KERNEL, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class ResNet1D(nn.Module):
    def __init__(self, in_channels: int = 12, stage_channels=STAGE_CHANNELS, dropout: float = DROPOUT):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stage_channels[0], kernel_size=STEM_KERNEL, padding=STEM_KERNEL // 2, bias=False),
            nn.BatchNorm1d(stage_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        stages = []
        c_in = stage_channels[0]
        for idx, c_out in enumerate(stage_channels):
            stride = 1 if idx == 0 else 2
            stages.append(BasicBlock1D(c_in, c_out, stride=stride))
            stages.append(BasicBlock1D(c_out, c_out, stride=1))
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(stage_channels[-1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.global_pool(x).squeeze(-1)
        return self.classifier(x).squeeze(-1)


def select_threshold(y_true: np.ndarray, prob: np.ndarray):
    thresholds = np.unique(np.r_[0.0, prob, 1.0])
    candidates = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        if specificity >= 0.90:
            candidates.append((sensitivity, specificity, float(t), pred))
    if candidates:
        sensitivity, specificity, threshold, pred = max(candidates, key=lambda z: (z[0], z[1], z[2]))
        return sensitivity, specificity, threshold, pred, True
    stats = []
    for t in thresholds:
        p = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, p, labels=[0, 1]).ravel()
        stats.append((tp / (tp + fn), tn / (tn + fp), float(t), p))
    sensitivity, specificity, threshold, pred = max(stats, key=lambda z: (z[0], z[1], z[2]))
    return sensitivity, specificity, threshold, pred, False


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    probs, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_n += len(yb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(yb.cpu().numpy())
    prob = np.concatenate(probs)
    y_true = np.concatenate(targets).astype(int)
    return total_loss / total_n, y_true, prob


def main() -> None:
    set_seed(SEED)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    db = pd.read_csv(ROOT / "ptbxl_database.csv")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    db["label"] = db["scp_codes"].apply(lambda c: int("AFIB" in c))
    train_df = db[db.strat_fold <= 8].copy()
    val_df = db[db.strat_fold == 9].copy()

    print("Loading training folds 1-8 and validation fold 9; fold 10 is not accessed.")
    X_train, y_train, id_train, patient_train = load_split(train_df, "train")
    X_val, y_val, id_val, patient_val = load_split(val_df, "validation")
    if set(patient_train) & set(patient_val):
        raise RuntimeError("Patient overlap between training and validation")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_ratio = float(n_neg / n_pos)

    results = []
    for weighting in ("none", "balanced_ratio"):
        set_seed(SEED)
        g = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)

        model = ResNet1D().to(device)
        pos_weight_val = 1.0 if weighting == "none" else pos_ratio
        pos_weight_tensor = None if weighting == "none" else torch.tensor([pos_ratio], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        best_auprc = -1.0
        best_epoch = 0
        best_probs = None
        epochs_no_improve = 0
        history = []
        ckpt_path = OUT / f"best_{weighting}.pt"

        print(f"\n--- Training ResNet1D (class_weight={weighting}, pos_weight={pos_weight_val:.4f}) ---")
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            train_loss_sum = 0.0
            train_n = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(yb)
                train_n += len(yb)

            train_loss = train_loss_sum / train_n
            val_loss, y_val_arr, val_prob = evaluate(model, val_loader, criterion, device)
            val_auroc = float(roc_auc_score(y_val_arr, val_prob))
            val_auprc = float(average_precision_score(y_val_arr, val_prob))
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auroc": val_auroc,
                "val_auprc": val_auprc,
            })
            print(
                f"Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_auroc={val_auroc:.4f} | val_auprc={val_auprc:.4f}",
                flush=True,
            )

            if val_auprc > best_auprc:
                best_auprc = val_auprc
                best_epoch = epoch
                best_probs = val_prob
                epochs_no_improve = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auroc": val_auroc,
                    "val_auprc": val_auprc,
                    "class_weight": weighting,
                    "positive_weight": pos_weight_val,
                }, ckpt_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val_auprc={best_auprc:.4f})")
                    break

        pd.DataFrame(history).to_csv(OUT / f"history_{weighting}.csv", index=False)

        y_val_int = y_val.astype(int)
        sensitivity, specificity, threshold, pred, constraint_met = select_threshold(y_val_int, best_probs)
        tn, fp, fn, tp = confusion_matrix(y_val_int, pred, labels=[0, 1]).ravel()
        result = {
            "class_weight": weighting,
            "positive_weight": pos_weight_val,
            "best_epoch": best_epoch,
            "epochs_trained": len(history),
            "threshold": threshold,
            "specificity_constraint_met": constraint_met,
            "validation_auroc": float(roc_auc_score(y_val_int, best_probs)),
            "validation_auprc": float(average_precision_score(y_val_int, best_probs)),
            "sensitivity": float(recall_score(y_val_int, pred, zero_division=0)),
            "specificity": float(specificity),
            "precision": float(precision_score(y_val_int, pred, zero_division=0)),
            "f1": float(f1_score(y_val_int, pred, zero_division=0)),
            "brier": float(brier_score_loss(y_val_int, best_probs)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "checkpoint_path": str(ckpt_path),
        }
        results.append(result)
        pd.DataFrame({
            "ecg_id": id_val,
            "patient_id": patient_val,
            "label": y_val_int,
            "probability": best_probs,
        }).to_csv(OUT / f"validation_predictions_{weighting}.csv", index=False)

    payload = {
        "run_id": "resnet1d_baseline_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "research_disclaimer": "Research-only prototype; not a clinically validated diagnostic system.",
        "seed": SEED,
        "device": str(device),
        "architecture": {
            "type": "ResNet1D",
            "in_channels": 12,
            "stem_kernel": STEM_KERNEL,
            "stage_channels": STAGE_CHANNELS,
            "blocks_per_stage": 2,
            "block_kernel": BLOCK_KERNEL,
            "global_pool": "adaptive_average",
            "dropout": DROPOUT,
        },
        "preprocessing": "raw_mV_unfiltered_unnormalized",
        "sampling_rate_hz": 100,
        "samples_per_record": 1000,
        "lead_order": LEADS,
        "hyperparameters": {
            "optimizer": "AdamW",
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "checkpoint_metric": "validation_auprc",
            "loss": "BCEWithLogitsLoss",
        },
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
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
    print("\n" + json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

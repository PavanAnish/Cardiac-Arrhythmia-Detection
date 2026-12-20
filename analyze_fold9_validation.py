"""Generate fold 9 calibration plots, threshold curves, and exploratory subgroup checks.

Strictly accesses strat_fold == 9 and saved fold 9 validation predictions.
Fold 10 is never accessed.
"""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path("data")
EXP = ROOT / "experiments"
OUT = EXP / "fold9_validation_analysis"
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("Logistic (none)", EXP / "logistic_baseline_v1" / "validation_predictions_none.csv", EXP / "logistic_baseline_v1" / "metrics.json", "none"),
    ("CompactCNN1D (none)", EXP / "cnn1d_baseline_v1" / "validation_predictions_none.csv", EXP / "cnn1d_baseline_v1" / "metrics.json", "none"),
    ("CompactCNN1D (weighted)", EXP / "cnn1d_baseline_v1" / "validation_predictions_balanced_ratio.csv", EXP / "cnn1d_baseline_v1" / "metrics.json", "balanced_ratio"),
    ("ResNet1D (none)", EXP / "resnet1d_baseline_v1" / "validation_predictions_none.csv", EXP / "resnet1d_baseline_v1" / "metrics.json", "none"),
    ("ResNet1D (weighted)", EXP / "resnet1d_baseline_v1" / "validation_predictions_balanced_ratio.csv", EXP / "resnet1d_baseline_v1" / "metrics.json", "balanced_ratio"),
]


def compute_ece(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(prob[mask].mean()))
    return float(ece)


def load_threshold(metrics_path: Path, class_weight: str) -> dict:
    data = json.loads(metrics_path.read_text())
    for r in data["results"]:
        if r["class_weight"] == class_weight:
            return r
    raise KeyError(f"{class_weight} not found in {metrics_path}")


def main() -> None:
    db = pd.read_csv(ROOT / "ptbxl_database.csv")
    val_meta = db[db["strat_fold"] == 9].copy()
    val_meta["scp_codes_dict"] = val_meta["scp_codes"].apply(ast.literal_eval)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax_cal, ax_pr, ax_roc, ax_thr = axes.ravel()

    summary_rows = []
    merged_preds = val_meta[["ecg_id", "patient_id", "baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "pacemaker", "scp_codes_dict"]].copy()

    for label, pred_path, metrics_path, cw in CANDIDATES:
        pred_df = pd.read_csv(pred_path)
        if len(pred_df) != len(val_meta):
            raise RuntimeError(f"Row count mismatch in {pred_path}: {len(pred_df)} vs {len(val_meta)}")
        m = load_threshold(metrics_path, cw)
        y = pred_df["label"].to_numpy(dtype=int)
        p = pred_df["probability"].to_numpy(dtype=float)
        thr = float(m["threshold"])

        # Store predictions for subgroup analysis
        merged_preds[f"prob__{label}"] = pred_df.set_index("ecg_id").loc[merged_preds["ecg_id"], "probability"].to_numpy()
        merged_preds[f"pred__{label}"] = (merged_preds[f"prob__{label}"] >= thr).astype(int)
        merged_preds["afib_label"] = pred_df.set_index("ecg_id").loc[merged_preds["ecg_id"], "label"].to_numpy()

        ece = compute_ece(y, p, n_bins=10)
        brier = float(brier_score_loss(y, p))
        auroc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
        summary_rows.append({
            "model": label,
            "auroc": auroc,
            "auprc": auprc,
            "brier": brier,
            "ece_10bin": ece,
            "threshold": thr,
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "precision": m["precision"],
            "f1": m["f1"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
        })

        # 1. Reliability curve
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax_cal.plot(mean_pred, frac_pos, marker="o", linewidth=1.6, label=f"{label} (ECE={ece:.3f})")

        # 2. PR curve
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, linewidth=1.6, label=f"{label} (AUPRC={auprc:.3f})")

        # 3. ROC curve
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, linewidth=1.6, label=f"{label} (AUROC={auroc:.3f})")

        # 4. Specificity vs Sensitivity curve
        ax_thr.plot(1.0 - fpr, tpr, linewidth=1.6, label=label)
        ax_thr.scatter([m["specificity"]], [m["sensitivity"]], s=45, zorder=5)

    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfectly calibrated")
    ax_cal.set_title("Fold 9 Calibration (10-Quantile Reliability)")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed AFIB Fraction")
    ax_cal.legend(fontsize=8, loc="upper left")
    ax_cal.grid(alpha=0.25)

    prevalence = float(merged_preds["afib_label"].mean())
    ax_pr.axhline(prevalence, color="k", linestyle="--", linewidth=1, label=f"Prevalence ({prevalence:.3f})")
    ax_pr.set_title("Fold 9 Precision-Recall Curve")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=8, loc="lower left")
    ax_pr.grid(alpha=0.25)

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_roc.set_title("Fold 9 ROC Curve")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_roc.grid(alpha=0.25)

    ax_thr.axvline(0.90, color="crimson", linestyle="--", linewidth=1.2, label="Min Specificity = 0.90")
    ax_thr.set_title("Fold 9 Sensitivity vs. Specificity (dots = selected)")
    ax_thr.set_xlabel("Specificity")
    ax_thr.set_ylabel("Sensitivity")
    ax_thr.set_xlim(0.75, 1.01)
    ax_thr.set_ylim(0.20, 1.02)
    ax_thr.legend(fontsize=8, loc="lower left")
    ax_thr.grid(alpha=0.25)

    plt.tight_layout()
    plot_path = OUT / "reliability_and_threshold_curves.png"
    plt.savefig(plot_path, dpi=180)
    plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT / "calibration_and_threshold_summary.csv", index=False)

    # Exploratory subgroup analysis on fold 9 for top neural candidates
    focus_models = ["CompactCNN1D (none)", "ResNet1D (none)", "ResNet1D (weighted)"]
    subgroup_defs = []

    # Metadata quality flags (non-null / non-empty in PTB-XL)
    for col in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "pacemaker"]:
        has_flag = merged_preds[col].notna() & (merged_preds[col].astype(str).str.strip() != "")
        subgroup_defs.append((f"meta_{col}_present", has_flag))
        subgroup_defs.append((f"meta_{col}_absent", ~has_flag))

    # Top co-occurring SCP codes on fold 9
    for code in ["NORM", "SR", "STACH", "SBRAD", "PACE", "AFLT", "LVH", "IMI", "PVC", "PAC"]:
        has_code = merged_preds["scp_codes_dict"].apply(lambda d: code in d)
        subgroup_defs.append((f"scp_{code}", has_code))

    subgroup_rows = []
    for sg_name, mask in subgroup_defs:
        sub = merged_preds[mask]
        n_total = len(sub)
        n_pos = int(sub["afib_label"].sum())
        n_neg = n_total - n_pos
        if n_total == 0:
            continue
        for model_name in focus_models:
            y_sub = sub["afib_label"].to_numpy(dtype=int)
            p_sub = sub[f"prob__{model_name}"].to_numpy(dtype=float)
            yhat_sub = sub[f"pred__{model_name}"].to_numpy(dtype=int)
            tn, fp, fn, tp = confusion_matrix(y_sub, yhat_sub, labels=[0, 1]).ravel()
            sens = float(tp / (tp + fn)) if (tp + fn) > 0 else None
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
            auroc_sub = float(roc_auc_score(y_sub, p_sub)) if (n_pos > 0 and n_neg > 0) else None
            subgroup_rows.append({
                "subgroup": sg_name,
                "model": model_name,
                "n_total": n_total,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "auroc": auroc_sub,
                "sensitivity": sens,
                "specificity": spec,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            })

    sg_df = pd.DataFrame(subgroup_rows)
    sg_df.to_csv(OUT / "fold9_subgroup_analysis.csv", index=False)

    print("=== Fold 9 Calibration & Threshold Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Fold 9 Exploratory Subgroups (ResNet1D none vs weighted) ===")
    view = sg_df[sg_df["model"].isin(["ResNet1D (none)", "ResNet1D (weighted)"])]
    print(view.to_string(index=False))
    print(f"\nSaved plot: {plot_path}")


if __name__ == "__main__":
    main()

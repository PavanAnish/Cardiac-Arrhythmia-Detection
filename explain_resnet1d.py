"""Exploratory 1D Grad-CAM and lead-occlusion explainability for frozen ResNet1D (none).

Evaluated on validation fold 9 examples only; fold 10 is not accessed.
Research-only prototype; attribution maps are exploratory and not clinical explanations.
"""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wfdb

from train_resnet1d_baseline import ResNet1D

ROOT = Path("data")
EXP = ROOT / "experiments"
OUT = EXP / "explainability_v1"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def compute_gradcam_1d(model: ResNet1D, x: torch.Tensor) -> tuple[float, float, np.ndarray]:
    """Compute probability, raw logit, and 1D Grad-CAM over the 1000-sample timeline."""
    activations = []
    gradients = []

    def fwd_hook(_module, _inp, output):
        activations.append(output)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.stages[-1]
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad()
        logit = model(x)
        prob = torch.sigmoid(logit).item()
        logit_val = float(logit.item())
        logit.backward()

        act = activations[0].detach()[0]   # (C, T')
        grad = gradients[0].detach()[0]    # (C, T')
        weights = grad.mean(dim=-1, keepdim=True)  # (C, 1)
        cam = torch.relu((weights * act).sum(dim=0))  # (T',)
        cam_up = F.interpolate(cam.view(1, 1, -1), size=1000, mode="linear", align_corners=False)
        cam_np = cam_up.view(-1).cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        return prob, logit_val, cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()


def compute_lead_occlusion(model: ResNet1D, x: torch.Tensor, base_prob: float) -> list[dict]:
    """Measure probability drop when each lead is zeroed individually."""
    drops = []
    with torch.no_grad():
        for idx, lead in enumerate(LEADS):
            x_occ = x.clone()
            x_occ[:, idx, :] = 0.0
            occ_prob = float(torch.sigmoid(model(x_occ)).item())
            drops.append({
                "lead": lead,
                "occluded_prob": occ_prob,
                "prob_drop": float(base_prob - occ_prob),
            })
    return drops


def plot_case(ecg_id: int, case_type: str, scp_codes: dict, sig: np.ndarray, cam: np.ndarray,
              lead_drops: list[dict], prob: float, threshold: float, out_path: Path) -> None:
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], width_ratios=[2.5, 1.0])

    # Top-left + Top-right: 4 representative leads (I, II, V1, V5) with Grad-CAM shading
    ax_ecg = fig.add_subplot(gs[0, :])
    t = np.arange(1000) / 100.0
    show_leads = [("I", 0), ("II", 1), ("V1", 6), ("V5", 10)]
    offsets = [3.0, 1.5, 0.0, -1.5]
    for (lname, lidx), off in zip(show_leads, offsets):
        trace = sig[:, lidx]
        trace_clipped = np.clip(trace, -1.2, 1.2)
        ax_ecg.plot(t, trace_clipped + off, linewidth=0.9, label=lname)
        ax_ecg.text(-0.25, off, lname, fontsize=9, fontweight="bold", va="center")
    # Overlay Grad-CAM intensity as background shading
    for i in range(0, 1000, 4):
        alpha = float(cam[i]) * 0.45
        if alpha > 0.02:
            ax_ecg.axvspan(t[i], t[min(i + 4, 999)], color="crimson", alpha=alpha, lw=0)
    ax_ecg.set_xlim(0, 10)
    ax_ecg.set_ylim(-2.5, 4.0)
    ax_ecg.set_yticks([])
    ax_ecg.set_xlabel("Time (s)")
    ax_ecg.set_title(
        f"ECG {ecg_id} ({case_type}) | p(AFIB)={prob:.4f} (threshold={threshold:.4f}) | "
        f"SCP={list(scp_codes.keys())} | Red shading = 1D Grad-CAM"
    )
    ax_ecg.grid(axis="x", alpha=0.2)

    # Bottom-left: Grad-CAM profile
    ax_cam = fig.add_subplot(gs[1, 0])
    ax_cam.fill_between(t, cam, color="crimson", alpha=0.35)
    ax_cam.plot(t, cam, color="crimson", linewidth=1.2)
    ax_cam.set_xlim(0, 10)
    ax_cam.set_ylim(0, 1.05)
    ax_cam.set_xlabel("Time (s)")
    ax_cam.set_ylabel("Normalized Grad-CAM")
    ax_cam.set_title("Temporal Attribution Profile (ResNet1D final residual stage)")
    ax_cam.grid(alpha=0.25)

    # Bottom-right: Lead occlusion importance
    ax_lead = fig.add_subplot(gs[1, 1])
    leads_lbl = [d["lead"] for d in lead_drops]
    vals = [d["prob_drop"] for d in lead_drops]
    colors = ["crimson" if v > 0 else "steelblue" for v in vals]
    y_pos = np.arange(len(leads_lbl))
    ax_lead.barh(y_pos, vals, color=colors, alpha=0.85)
    ax_lead.set_yticks(y_pos)
    ax_lead.set_yticklabels(leads_lbl, fontsize=8)
    ax_lead.invert_yaxis()
    ax_lead.axvline(0, color="k", linewidth=0.8)
    ax_lead.set_xlabel("Δ p(AFIB) when lead zeroed")
    ax_lead.set_title("Lead Occlusion Sensitivity")
    ax_lead.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    metrics = json.loads((EXP / "resnet1d_baseline_v1" / "metrics.json").read_text())
    res_none = [r for r in metrics["results"] if r["class_weight"] == "none"][0]
    threshold = float(res_none["threshold"])

    preds = pd.read_csv(EXP / "resnet1d_baseline_v1" / "validation_predictions_none.csv")
    db = pd.read_csv(ROOT / "ptbxl_database.csv")
    val_db = db[db["strat_fold"] == 9][["ecg_id", "filename_lr", "scp_codes"]].copy()
    val_db["scp_codes_dict"] = val_db["scp_codes"].apply(ast.literal_eval)
    df = preds.merge(val_db, on="ecg_id", how="inner")
    df["pred"] = (df["probability"] >= threshold).astype(int)

    # Select 4 representative fold 9 cases
    tp_row = df[(df["label"] == 1) & (df["pred"] == 1)].sort_values("probability", ascending=False).iloc[0]
    fp_row = df[(df["label"] == 0) & (df["pred"] == 1)].sort_values("probability", ascending=False).iloc[0]
    fn_row = df[(df["label"] == 1) & (df["pred"] == 0)].sort_values("probability", ascending=True).iloc[0]
    tn_row = df[(df["label"] == 0) & (df["pred"] == 0)].sort_values("probability", ascending=True).iloc[0]

    selected = [
        ("True_Positive_HighConf", tp_row),
        ("False_Positive_Confounder", fp_row),
        ("False_Negative_Missed", fn_row),
        ("True_Negative_LowConf", tn_row),
    ]

    device = torch.device("cpu")
    model = ResNet1D()
    ckpt = torch.load(EXP / "resnet1d_baseline_v1" / "best_none.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    summary = []
    for case_type, row in selected:
        sig, _ = wfdb.rdsamp(str(ROOT / "waveforms" / row["filename_lr"]))
        x = torch.from_numpy(sig.T.astype(np.float32)).unsqueeze(0)
        prob, logit_val, cam = compute_gradcam_1d(model, x)
        lead_drops = compute_lead_occlusion(model, x, prob)
        top_leads = sorted(lead_drops, key=lambda d: abs(d["prob_drop"]), reverse=True)[:3]
        out_png = OUT / f"{case_type}_ecg_{int(row['ecg_id'])}.png"
        plot_case(int(row["ecg_id"]), case_type, row["scp_codes_dict"], sig, cam, lead_drops, prob, threshold, out_png)
        summary.append({
            "case_type": case_type,
            "ecg_id": int(row["ecg_id"]),
            "true_label": int(row["label"]),
            "predicted_prob": prob,
            "threshold": threshold,
            "scp_codes": row["scp_codes_dict"],
            "top_3_occlusion_leads": top_leads,
            "plot_path": str(out_png),
        })
        print(f"{case_type}: ecg_id={int(row['ecg_id'])}, p={prob:.4f}, top_lead={top_leads[0]['lead']} ({top_leads[0]['prob_drop']:+.4f})")

    (OUT / "explainability_summary.json").write_text(json.dumps({
        "research_disclaimer": "Exploratory attribution on fold 9 only; not clinical validation.",
        "model": "ResNet1D (none)",
        "cases": summary,
    }, indent=2) + "\n")
    print(f"Saved explainability outputs to {OUT}")


if __name__ == "__main__":
    main()

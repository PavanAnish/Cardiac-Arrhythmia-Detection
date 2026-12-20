"""CardioSense Research-Only Inspection Interface (Local HTTP Server).

Run with:
    .venv/bin/python app.py
Then open http://127.0.0.1:8765 in a browser.

Limitations:
- Research prototype only; NOT a clinically validated diagnostic system.
- Inspects validation fold 9 records using the frozen ResNet1D (none) checkpoint.
"""
import argparse
import ast
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch
import wfdb

from explain_resnet1d import compute_gradcam_1d, compute_lead_occlusion
from train_resnet1d_baseline import ResNet1D

ROOT = Path("data")
EXP = ROOT / "experiments"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_LEADS_UPPER = [lead.upper() for lead in LEADS]

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CardioSense — Research-Only AFIB ECG Inspector</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  .banner { background: #991b1b; color: #fef2f2; padding: 10px 20px; font-weight: 600; font-size: 14px; text-align: center; }
  .container { max-width: 1120px; margin: 24px auto; padding: 0 20px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 18px; }
  h1, h2 { margin-top: 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .stat { background: #0f172a; padding: 12px; border-radius: 8px; border: 1px solid #334155; }
  .stat .label { font-size: 12px; color: #94a3b8; }
  .stat .value { font-size: 20px; font-weight: 700; margin-top: 4px; color: #38bdf8; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  input, button { padding: 8px 12px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
  button { background: #2563eb; border-color: #2563eb; cursor: pointer; font-weight: 600; }
  button.secondary { background: #334155; border-color: #475569; }
  button:hover { opacity: 0.92; }
  canvas { width: 100%; height: 340px; background: #0b1120; border-radius: 8px; border: 1px solid #334155; margin-top: 12px; }
  .meta { font-size: 13px; color: #cbd5e1; line-height: 1.6; margin-top: 10px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .pos { background: #dc2626; color: #fff; }
  .neg { background: #059669; color: #fff; }
</style>
</head>
<body>
  <div class="banner">RESEARCH PROTOTYPE ONLY — NOT FOR CLINICAL DIAGNOSIS OR PATIENT CARE (PTB-XL 1.0.3, 100 Hz)</div>
  <div class="container">
    <div class="card">
      <h1>CardioSense: AFIB Annotation Detection Inspector</h1>
      <p style="color:#94a3b8;margin-bottom:10px;">Frozen primary model: <code>ResNet1D (none)</code> (raw 100 Hz mV, no filtering/normalization) | Fold 9 threshold (specificity &ge; 0.90): <code id="thr">—</code></p>
      <p style="color:#cbd5e1;font-size:13px;margin-bottom:14px;"><b>Scope &amp; Limitations:</b> Detects whether PTB-XL SCP codes include <code>AFIB</code>. A negative output means <i>no AFIB annotation</i>, not a healthy ECG. Model probability <code>p(AFIB)</code> is an uncalibrated/research score, not clinical certainty; at 6.92% prevalence on Fold 10, precision was 0.4850 (155 false positives across 2,046 non-AFIB ECGs, concentrated in rhythm confounders such as AFLT, PACE, PVC, SBRAD, and PAC). Grad-CAM and occlusion are exploratory only.</p>
      <div class="grid" id="summary-grid"></div>
    </div>

    <div class="card">
      <h2>Fold 9 Record Explorer &amp; 1D Grad-CAM</h2>
      <div class="controls">
        <label>Fold 9 ECG ID: <input id="ecg-input" type="number" value="5330" /></label>
        <button onclick="loadEcg()">Analyze ECG</button>
        <button class="secondary" onclick="pick(5330)">TP Example (5330)</button>
        <button class="secondary" onclick="pick(3905)">FP Example (3905)</button>
        <button class="secondary" onclick="pick(7191)">FN Example (7191)</button>
        <button class="secondary" onclick="pick(12869)">TN Example (12869)</button>
      </div>
      <div class="meta" id="ecg-meta">Select an ECG to inspect waveform, 1D Grad-CAM, and lead occlusion sensitivity.</div>
      <canvas id="ecg-canvas" width="1060" height="340"></canvas>
    </div>
  </div>

<script>
async function init() {
  const res = await fetch('/api/summary');
  const data = await res.json();
  document.getElementById('thr').textContent = data.frozen_threshold.toFixed(4);
  const grid = document.getElementById('summary-grid');
  const items = [
    ['Fold 10 AUROC', data.fold10.auroc.toFixed(4)],
    ['Fold 10 AUPRC', data.fold10.auprc.toFixed(4)],
    ['Fold 10 Sensitivity', data.fold10.sensitivity.toFixed(4)],
    ['Fold 10 Specificity', data.fold10.specificity.toFixed(4)],
  ];
  grid.innerHTML = items.map(([k, v]) => `<div class="stat"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');
  loadEcg();
}

function pick(id) {
  document.getElementById('ecg-input').value = id;
  loadEcg();
}

async function loadEcg() {
  const id = document.getElementById('ecg-input').value;
  const metaEl = document.getElementById('ecg-meta');
  metaEl.textContent = 'Running ResNet1D + Grad-CAM...';
  const res = await fetch(`/api/predict?ecg_id=${encodeURIComponent(id)}`);
  const d = await res.json();
  if (d.error) {
    metaEl.innerHTML = `<span style="color:#f87171">${d.error}</span>`;
    return;
  }
  const predBadge = d.predicted ? '<span class="badge pos">PRED: AFIB</span>' : '<span class="badge neg">PRED: NO AFIB</span>';
  const trueBadge = d.true_label ? '<span class="badge pos">TRUE: AFIB</span>' : '<span class="badge neg">TRUE: NO AFIB</span>';
  const topLeads = d.top_leads.map(l => `${l.lead} (${l.prob_drop >= 0 ? '+' : ''}${l.prob_drop.toFixed(4)})`).join(', ');
  metaEl.innerHTML = `${predBadge} ${trueBadge} &nbsp; <b>p(AFIB):</b> ${d.probability.toFixed(4)} &nbsp; <b>SCP:</b> ${JSON.stringify(d.scp_codes)}<br/><b>Top occlusion leads:</b> ${topLeads}`;
  drawChart(d.leads, d.gradcam);
}

function drawChart(leads, cam) {
  const canvas = document.getElementById('ecg-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  // Grad-CAM background shading
  const stepX = W / cam.length;
  for (let i = 0; i < cam.length; i += 2) {
    const a = Math.min(0.45, cam[i] * 0.45);
    if (a > 0.02) {
      ctx.fillStyle = `rgba(239, 68, 68, ${a})`;
      ctx.fillRect(i * stepX, 0, stepX * 2 + 0.5, H);
    }
  }
  const names = ['I', 'II', 'V1', 'V5'];
  const colors = ['#38bdf8', '#fbbf24', '#34d399', '#f472b6'];
  names.forEach((name, idx) => {
    const sig = leads[name];
    const centerY = (idx + 0.5) * (H / names.length);
    const scaleY = 26;
    ctx.strokeStyle = colors[idx];
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let i = 0; i < sig.length; i++) {
      const x = (i / (sig.length - 1)) * W;
      const clamped = Math.max(-1.3, Math.min(1.3, sig[i]));
      const y = centerY - clamped * scaleY;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText(name, 8, centerY - 22);
  });
}

init();
</script>
</body>
</html>
"""


class CardioSenseState:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = ResNet1D()
        ckpt = torch.load(EXP / "resnet1d_baseline_v1" / "best_none.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        val_metrics = json.loads((EXP / "resnet1d_baseline_v1" / "metrics.json").read_text())
        self.threshold = float([r for r in val_metrics["results"] if r["class_weight"] == "none"][0]["threshold"])
        f10_metrics = json.loads((EXP / "fold10_final_evaluation" / "metrics.json").read_text())
        self.fold10_primary = [r for r in f10_metrics["results"] if r["model"] == "ResNet1D (none)"][0]

        db = pd.read_csv(ROOT / "ptbxl_database.csv")
        val_df = db[db["strat_fold"] == 9].copy()
        val_df["scp_codes_dict"] = val_df["scp_codes"].apply(ast.literal_eval)
        val_df["label"] = val_df["scp_codes_dict"].apply(lambda c: int("AFIB" in c))
        self.val_by_id = val_df.set_index("ecg_id").to_dict(orient="index")

    def inspect_ecg(self, ecg_id: int) -> dict:
        if ecg_id not in self.val_by_id:
            return {"error": f"ECG ID {ecg_id} is not in validation fold 9."}
        row = self.val_by_id[ecg_id]
        base_path = ROOT / "waveforms" / row["filename_lr"]
        if not (base_path.with_suffix(".hea").is_file() and base_path.with_suffix(".dat").is_file()):
            return {"error": f"Missing WFDB .hea/.dat files for ECG ID {ecg_id}."}
        try:
            sig, meta = wfdb.rdsamp(str(base_path))
        except Exception as exc:
            return {"error": f"Malformed or unreadable WFDB record for ECG ID {ecg_id}: {exc}"}

        if sig.shape != (1000, 12):
            return {"error": f"Unexpected signal shape {sig.shape}; expected (1000, 12)."}
        if meta.get("fs") != 100:
            return {"error": f"Unexpected sampling rate {meta.get('fs')} Hz; expected 100 Hz."}
        sig_leads = [s.strip().upper() for s in meta.get("sig_name", [])]
        if sig_leads != EXPECTED_LEADS_UPPER:
            return {"error": f"Lead-order/name mismatch: {meta.get('sig_name')}."}
        units = meta.get("units") or []
        if units and any(str(u).strip().lower() != "mv" for u in units):
            return {"error": f"Unexpected signal units {units}; expected mV."}
        if not np.isfinite(sig).all():
            return {"error": f"Non-finite values detected in ECG ID {ecg_id}."}

        x = torch.from_numpy(sig.T.astype(np.float32)).unsqueeze(0)
        prob, _logit, cam = compute_gradcam_1d(self.model, x)
        drops = compute_lead_occlusion(self.model, x, prob)
        top_leads = sorted(drops, key=lambda d: abs(d["prob_drop"]), reverse=True)[:4]
        return {
            "ecg_id": ecg_id,
            "true_label": int(row["label"]),
            "probability": prob,
            "threshold": self.threshold,
            "predicted": int(prob >= self.threshold),
            "scp_codes": row["scp_codes_dict"],
            "gradcam": [round(float(v), 4) for v in cam],
            "top_leads": top_leads,
            "leads": {
                "I": [round(float(v), 4) for v in sig[:, 0]],
                "II": [round(float(v), 4) for v in sig[:, 1]],
                "V1": [round(float(v), 4) for v in sig[:, 6]],
                "V5": [round(float(v), 4) for v in sig[:, 10]],
            },
        }


def make_handler(state: CardioSenseState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/summary":
                self._send_json({
                    "model": "ResNet1D (none)",
                    "frozen_threshold": state.threshold,
                    "fold10": state.fold10_primary,
                })
            elif parsed.path == "/api/predict":
                qs = parse_qs(parsed.query)
                try:
                    ecg_id = int(qs.get("ecg_id", ["5330"])[0])
                except ValueError:
                    self._send_json({"error": "Invalid ecg_id"}, status=400)
                    return
                self._send_json(state.inspect_ecg(ecg_id))
            else:
                self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Run self-check and exit")
    args = parser.parse_args()

    state = CardioSenseState()
    if args.check:
        res = state.inspect_ecg(5330)
        print(f"Self-check OK: ecg_id={res['ecg_id']}, prob={res['probability']:.4f}, predicted={res['predicted']}")
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"CardioSense research-only UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

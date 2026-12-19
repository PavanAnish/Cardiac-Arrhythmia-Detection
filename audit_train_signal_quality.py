"""Screen PTB-XL training folds (1-8) for exploratory signal-quality flags.

The script preserves raw waveforms. Thresholds are screening candidates only,
not validated criteria for exclusion or correction. Missing records are fetched
from the official PTB-XL 1.0.3 PhysioNet path and results are checkpointed.
"""
import ast
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import wfdb

DATA = Path("data")
WAVE = DATA / "waveforms"
OUT = DATA / "quality_reports"
OUT.mkdir(parents=True, exist_ok=True)
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
OUTPUT = OUT / "train_folds_1_8_quality_flags.csv"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

df = pd.read_csv(DATA / "ptbxl_database.csv")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
df["has_afib"] = df["scp_codes"].apply(lambda x: int("AFIB" in x))
df = df[df.strat_fold <= 8].copy()

# Resume safely by ECG ID so interrupted runs do not repeat completed work.
done = set()
if OUTPUT.exists():
    done = set(pd.read_csv(OUTPUT, usecols=["ecg_id"])["ecg_id"].astype(int))
pending = df[~df.ecg_id.astype(int).isin(done)]
print(f"Training-fold records: {len(df)}; already audited: {len(done)}; pending: {len(pending)}")

def get_record(relative):
    path = WAVE / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".hea", ".dat"):
        dest = Path(str(path) + ext)
        if not dest.exists():
            urllib.request.urlretrieve(BASE_URL + relative + ext, dest)
    return path

for count, (_, row) in enumerate(pending.iterrows(), start=1):
    try:
        signal, meta = wfdb.rdsamp(str(get_record(row.filename_lr)))
        if signal.shape != (1000, 12) or meta["fs"] != 100:
            raise ValueError(f"Unexpected shape/rate: {signal.shape}/{meta['fs']}")
        # Ten 1-second windows; robust median tracks slow baseline movement.
        sec = signal.reshape(10, 100, 12)
        med = np.median(sec, axis=1)
        peaks = np.max(np.abs(signal), axis=0)
        drift = (np.abs(med[-1] - med[0]) > 1.0) | ((med.max(axis=0) - med.min(axis=0)) > 2.0)
        steps = np.max(np.abs(np.diff(signal, axis=0)))
        peak_lead = int(np.argmax(peaks))
        result = {
            "ecg_id": int(row.ecg_id), "patient_id": row.patient_id,
            "strat_fold": int(row.strat_fold), "afib": int(row.has_afib),
            "peak_abs_mV": float(peaks.max()), "peak_lead": LEADS[peak_lead],
            "max_adjacent_step_mV": float(steps),
            "large_excursion_gt5mV": bool((peaks > 5.0).any()),
            "sustained_drift_candidate": bool(drift.any()),
            "abrupt_step_candidate": bool(steps > 5.0),
            "finite": bool(np.isfinite(signal).all()),
        }
        pd.DataFrame([result]).to_csv(OUTPUT, mode="a", header=not OUTPUT.exists(), index=False)
    except Exception as e:
        print(f"FAILED ECG {row.ecg_id}: {e}")
    if count % 250 == 0:
        print(f"Processed pending {count}/{len(pending)}")

if OUTPUT.exists():
    result = pd.read_csv(OUTPUT)
    print("\nAUDIT SUMMARY (exploratory flags; no records altered/excluded)")
    print("Completed:", len(result), "of", len(df))
    print(result.groupby("afib").agg(
        recordings=("ecg_id", "count"), patients=("patient_id", "nunique"),
        peak_over_5mV=("large_excursion_gt5mV", "sum"),
        drift_candidates=("sustained_drift_candidate", "sum"),
        abrupt_step_candidates=("abrupt_step_candidate", "sum"),
        nonfinite=("finite", lambda x: (~x).sum()),
    ).to_string())
    print("Saved:", OUTPUT)

"""Screen PTB-XL training folds (1-8) for exploratory signal-quality flags.

The script preserves raw waveforms. Thresholds are screening candidates only,
not validated criteria for exclusion or correction. Missing records are fetched
from the official PTB-XL 1.0.3 PhysioNet path and results are checkpointed.
"""
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import requests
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

_thread_local = threading.local()


def _get_session():
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def get_record(relative):
    path = WAVE / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    session = _get_session()
    for ext in (".hea", ".dat"):
        dest = Path(str(path) + ext)
        if not dest.exists():
            for attempt in range(4):
                try:
                    resp = session.get(BASE_URL + relative + ext, timeout=30)
                    resp.raise_for_status()
                    tmp = dest.with_suffix(ext + ".tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(dest)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
    return path


def audit_one(row):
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
    return {
        "ecg_id": int(row.ecg_id), "patient_id": row.patient_id,
        "strat_fold": int(row.strat_fold), "afib": int(row.has_afib),
        "peak_abs_mV": float(peaks.max()), "peak_lead": LEADS[peak_lead],
        "max_adjacent_step_mV": float(steps),
        "large_excursion_gt5mV": bool((peaks > 5.0).any()),
        "sustained_drift_candidate": bool(drift.any()),
        "abrupt_step_candidate": bool(steps > 5.0),
        "finite": bool(np.isfinite(signal).all()),
    }


batch = []
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(audit_one, row): row.ecg_id for _, row in pending.iterrows()}
    for count, fut in enumerate(as_completed(futures), start=1):
        ecg_id = futures[fut]
        try:
            batch.append(fut.result())
        except Exception as e:
            print(f"FAILED ECG {ecg_id}: {e}")
        if len(batch) >= 50 or count == len(pending):
            if batch:
                pd.DataFrame(batch).to_csv(OUTPUT, mode="a", header=not OUTPUT.exists(), index=False)
                batch.clear()
        if count % 250 == 0 or count == len(pending):
            print(f"Processed pending {count}/{len(pending)}", flush=True)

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

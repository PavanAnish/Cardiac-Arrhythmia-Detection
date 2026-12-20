"""Download and validate PTB-XL 100 Hz waveforms for official fold 9 only.

Fold 10 is deliberately untouched. Existing complete files are reused;
downloads use temporary files and retries so interrupted transfers are safe.
"""
from pathlib import Path
import time

import pandas as pd
import requests
import wfdb

DATA = Path("data")
WAVE = DATA / "waveforms"
OUT = DATA / "quality_reports"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
db = pd.read_csv(DATA / "ptbxl_database.csv")
val = db[db.strat_fold == 9]
session = requests.Session()
rows = []

def download(relative, ext):
    dest = WAVE / (relative + ext)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return dest
    error = None
    for attempt in range(5):
        try:
            response = session.get(BASE + relative + ext, timeout=45)
            response.raise_for_status()
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(response.content)
            if not tmp.stat().st_size:
                raise IOError("empty download")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(str(error))

print(f"Preparing fold 9 only: {len(val)} records")
for n, (_, row) in enumerate(val.iterrows(), 1):
    base = row.filename_lr
    try:
        hea, dat = download(base, ".hea"), download(base, ".dat")
        signal, meta = wfdb.rdsamp(str(WAVE / base))
        ok = signal.shape == (1000, 12) and meta["fs"] == 100 and bool(__import__('numpy').isfinite(signal).all())
        rows.append({"ecg_id": int(row.ecg_id), "patient_id": row.patient_id,
                     "afib_label": int("AFIB" in str(row.scp_codes)),
                     "hea_present": hea.exists(), "dat_present": dat.exists(),
                     "shape": str(signal.shape), "fs": meta["fs"],
                     "finite": bool(__import__('numpy').isfinite(signal).all()), "valid": bool(ok), "error": ""})
    except Exception as exc:
        rows.append({"ecg_id": int(row.ecg_id), "patient_id": row.patient_id,
                     "hea_present": (WAVE / (base + ".hea")).exists(),
                     "dat_present": (WAVE / (base + ".dat")).exists(),
                     "shape": "", "fs": "", "finite": False, "valid": False, "error": str(exc)})
    if n % 100 == 0 or n == len(val):
        pd.DataFrame(rows).to_csv(OUT / "fold9_waveform_validation.csv", index=False)
        print(f"Processed {n}/{len(val)}; valid {sum(bool(r['valid']) for r in rows)}", flush=True)

result = pd.DataFrame(rows)
result.to_csv(OUT / "fold9_waveform_validation.csv", index=False)
print("\nFold 9 validation report:")
print("Records:", len(result), "valid:", int(result.valid.sum()), "invalid:", int((~result.valid).sum()))
print("Errors:", int((result.error.fillna('') != '').sum()))
print("Saved: data/quality_reports/fold9_waveform_validation.csv")
if (~result.valid).any():
    print(result.loc[~result.valid, ["ecg_id", "shape", "fs", "error"]].head(30).to_string(index=False))

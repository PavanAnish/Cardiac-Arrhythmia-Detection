"""Download and validate PTB-XL 100 Hz waveforms for official held-out test fold 10.

Existing complete files are reused; downloads use temporary files and retries.
"""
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
BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
LEADS_UPPER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def download(relative: str, ext: str) -> Path:
    dest = WAVE / (relative + ext)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return dest
    session = get_session()
    error = None
    for attempt in range(5):
        try:
            response = session.get(BASE + relative + ext, timeout=45)
            response.raise_for_status()
            tmp = dest.with_name(f"{dest.name}.{threading.get_ident()}.tmp")
            tmp.write_bytes(response.content)
            if not tmp.stat().st_size:
                raise IOError("empty download")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(str(error))


def process_row(row_dict: dict) -> dict:
    base = row_dict["filename_lr"]
    try:
        hea, dat = download(base, ".hea"), download(base, ".dat")
        signal, meta = wfdb.rdsamp(str(WAVE / base))
        lead_ok = [s.strip().upper() for s in meta["sig_name"]] == LEADS_UPPER
        finite_ok = bool(np.isfinite(signal).all())
        ok = signal.shape == (1000, 12) and meta["fs"] == 100 and lead_ok and finite_ok
        return {
            "ecg_id": int(row_dict["ecg_id"]),
            "patient_id": row_dict["patient_id"],
            "hea_present": hea.exists(),
            "dat_present": dat.exists(),
            "shape": str(signal.shape),
            "fs": meta["fs"],
            "lead_order_ok": lead_ok,
            "finite": finite_ok,
            "valid": bool(ok),
            "error": "",
        }
    except Exception as exc:
        return {
            "ecg_id": int(row_dict["ecg_id"]),
            "patient_id": row_dict["patient_id"],
            "hea_present": (WAVE / (base + ".hea")).exists(),
            "dat_present": (WAVE / (base + ".dat")).exists(),
            "shape": "",
            "fs": "",
            "lead_order_ok": False,
            "finite": False,
            "valid": False,
            "error": str(exc),
        }


def main() -> None:
    db = pd.read_csv(DATA / "ptbxl_database.csv")
    test_df = db[db["strat_fold"] == 10].copy()
    records = test_df[["ecg_id", "patient_id", "filename_lr"]].to_dict(orient="records")
    print(f"Preparing fold 10 held-out test waveforms: {len(records)} records")

    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(process_row, r) for r in records]
        for n, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if n % 250 == 0 or n == len(records):
                print(f"Processed {n}/{len(records)}; valid {sum(bool(r['valid']) for r in rows)}", flush=True)

    result = pd.DataFrame(rows).sort_values("ecg_id").reset_index(drop=True)
    out_csv = OUT / "fold10_waveform_validation.csv"
    result.to_csv(out_csv, index=False)
    print("\nFold 10 validation report:")
    print("Records:", len(result), "valid:", int(result["valid"].sum()), "invalid:", int((~result["valid"]).sum()))
    print("Errors:", int((result["error"].fillna("") != "").sum()))
    print(f"Saved: {out_csv}")
    if (~result["valid"]).any():
        print(result.loc[~result["valid"], ["ecg_id", "shape", "fs", "error"]].head(20).to_string(index=False))
        raise RuntimeError("Fold 10 waveform validation had invalid records")


if __name__ == "__main__":
    main()

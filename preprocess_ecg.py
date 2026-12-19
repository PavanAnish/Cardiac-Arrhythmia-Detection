
import ast
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

DATA_DIR = Path("data")
WAVE_DIR = DATA_DIR / "waveforms"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"

# Load metadata
df = pd.read_csv(DATA_DIR / "ptbxl_database.csv")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# AFIB binary labels
df["has_afib"] = df["scp_codes"].apply(
    lambda codes: int("AFIB" in codes)
)

# Use official training folds only
train_df = df[df["strat_fold"] <= 8]

afib = train_df[train_df["has_afib"] == 1].sample(
    n=100, random_state=42
)

non_afib = train_df[train_df["has_afib"] == 0].sample(
    n=100, random_state=42
)

samples = pd.concat([afib, non_afib]).sample(
    frac=1, random_state=42
).reset_index(drop=True)

X = []
y = []
ecg_ids = []
patient_ids = []
failed = []

def load_ecg(relative_path):
    local_path = WAVE_DIR / relative_path

    local_path.parent.mkdir(parents=True, exist_ok=True)

    for ext in [".hea", ".dat"]:
        file_path = Path(str(local_path) + ext)

        if not file_path.exists():
            url = BASE_URL + relative_path + ext
            urllib.request.urlretrieve(url, file_path)

    signal, metadata = wfdb.rdsamp(str(local_path))

    return signal, metadata

print("Starting 200-record preprocessing pilot...")

for index, row in samples.iterrows():
    try:
        signal, metadata = load_ecg(row["filename_lr"])

        # Expected: 1000 samples x 12 leads
        if signal.shape != (1000, 12):
            raise ValueError(f"Unexpected shape: {signal.shape}")

        if metadata["fs"] != 100:
            raise ValueError(f"Unexpected sampling rate: {metadata['fs']}")

        if not np.isfinite(signal).all():
            raise ValueError("Invalid NaN or infinite values")

        X.append(signal.astype(np.float32))
        y.append(row["has_afib"])
        ecg_ids.append(row["ecg_id"])
        patient_ids.append(row["patient_id"])

        if (index + 1) % 20 == 0:
            print(f"Processed {index + 1}/200")

    except Exception as error:
        failed.append((row["ecg_id"], str(error)))
        print(f"Failed ECG {row['ecg_id']}: {error}")

# Convert to NumPy arrays
X = np.stack(X)
y = np.asarray(y, dtype=np.int64)

# Save processed pilot dataset
output_file = OUTPUT_DIR / "afib_pilot_train.npz"

np.savez_compressed(
    output_file,
    X=X,
    y=y,
    ecg_ids=np.asarray(ecg_ids),
    patient_ids=np.asarray(patient_ids)
)

print("\nPREPROCESSING REPORT")
print("Successful recordings:", len(X))
print("Failed recordings:", len(failed))
print("Signal shape:", X.shape)
print("AFIB samples:", int(y.sum()))
print("Non-AFIB samples:", int(len(y) - y.sum()))
print("Signal minimum (mV):", float(X.min()))
print("Signal maximum (mV):", float(X.max()))
print("All signals finite:", bool(np.isfinite(X).all()))
print("Saved:", output_file)

if failed:
    print("\nFAILED RECORDS:")
    for item in failed:
        print(item)

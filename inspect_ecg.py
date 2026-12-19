
import pandas as pd
import ast
import wfdb
import matplotlib.pyplot as plt
import urllib.request
from pathlib import Path

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
DATA_DIR = Path("data")
WAVE_DIR = DATA_DIR / "waveforms"

df = pd.read_csv(DATA_DIR / "ptbxl_database.csv")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Identify AFIB and non-AFIB records
df["has_afib"] = df["scp_codes"].apply(
    lambda codes: "AFIB" in codes
)

# Select unique patients for this initial inspection
afib = (
    df[df["has_afib"]]
    .drop_duplicates("patient_id")
    .sample(n=3, random_state=42)
)

non_afib = (
    df[~df["has_afib"]]
    .drop_duplicates("patient_id")
    .sample(n=3, random_state=42)
)

samples = pd.concat([afib, non_afib])

def download_record(relative_path):
    local_path = WAVE_DIR / relative_path
    local_path.parent.mkdir(parents=True, exist_ok=True)

    for extension in [".hea", ".dat"]:
        local_file = Path(str(local_path) + extension)

        if not local_file.exists():
            url = BASE_URL + relative_path + extension
            print("Downloading:", relative_path + extension)
            urllib.request.urlretrieve(url, local_file)

    return str(local_path)

print("\nLOADING ECG SIGNALS")

for _, row in samples.iterrows():
    record_path = download_record(row["filename_lr"])

    signal, metadata = wfdb.rdsamp(record_path)

    print(
        f"ECG ID: {row['ecg_id']} | "
        f"AFIB: {row['has_afib']} | "
        f"Shape: {signal.shape} | "
        f"Sampling rate: {metadata['fs']} Hz"
    )

    # Plot all 12 ECG leads
    fig, axes = plt.subplots(12, 1, figsize=(14, 16))

    for i, ax in enumerate(axes):
        ax.plot(signal[:, i], linewidth=0.7)
        ax.set_ylabel(metadata["sig_name"][i])
        ax.grid(True, alpha=0.3)

    label = "AFIB" if row["has_afib"] else "Non-AFIB"

    fig.suptitle(
        f"ECG ID: {row['ecg_id']} - {label}",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()

print("\nECG INSPECTION COMPLETED")

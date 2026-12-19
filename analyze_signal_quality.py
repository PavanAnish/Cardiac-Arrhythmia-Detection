
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load processed pilot
data = np.load("data/processed/afib_pilot_train.npz")

X = data["X"]
y = data["y"]
ecg_ids = data["ecg_ids"]
patient_ids = data["patient_ids"]

leads = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

print("\n1. DATASET INTEGRITY")
print("Shape:", X.shape)
print("Unique ECG IDs:", len(np.unique(ecg_ids)))
print("Unique patients:", len(np.unique(patient_ids)))
print("Repeated patient recordings:", len(patient_ids) - len(np.unique(patient_ids)))

print("\n2. OVERALL SIGNAL STATISTICS")
print("Minimum:", np.min(X))
print("Maximum:", np.max(X))
print("Mean:", np.mean(X))
print("Standard deviation:", np.std(X))
print("99th percentile absolute amplitude:",
      np.percentile(np.abs(X), 99))
print("99.9th percentile absolute amplitude:",
      np.percentile(np.abs(X), 99.9))

print("\n3. PER-LEAD STATISTICS")

for i, lead in enumerate(leads):
    signal = X[:, :, i]

    print(
        f"{lead:5} | "
        f"Min: {signal.min():8.3f} | "
        f"Max: {signal.max():8.3f} | "
        f"Mean: {signal.mean():8.3f} | "
        f"Std: {signal.std():8.3f}"
    )

print("\n4. RECORDINGS WITH EXTREME AMPLITUDES")

peak_values = np.max(np.abs(X), axis=(1, 2))
top_indices = np.argsort(peak_values)[-5:][::-1]

for i in top_indices:
    lead_index = np.unravel_index(
        np.argmax(np.abs(X[i])),
        X[i].shape
    )[1]

    print(
        f"ECG ID: {ecg_ids[i]} | "
        f"Patient: {patient_ids[i]} | "
        f"AFIB: {y[i]} | "
        f"Peak: {peak_values[i]:.3f} mV | "
        f"Lead: {leads[lead_index]}"
    )

print("\n5. FLAT SIGNAL CHECK")

for i in range(len(X)):
    lead_std = np.std(X[i], axis=0)
    flat_leads = np.where(lead_std < 1e-6)[0]

    if len(flat_leads):
        print(
            f"ECG {ecg_ids[i]} has nearly flat leads:",
            [leads[j] for j in flat_leads]
        )

print("\n6. PLOT EXTREME RECORDINGS")

Path("data/quality_reports").mkdir(parents=True, exist_ok=True)

for i in top_indices[:3]:
    fig, axes = plt.subplots(12, 1, figsize=(14, 16))

    for j, ax in enumerate(axes):
        ax.plot(X[i, :, j], linewidth=0.7)
        ax.set_ylabel(leads[j])
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"ECG {ecg_ids[i]} | AFIB={y[i]} | "
        f"Peak={peak_values[i]:.3f} mV"
    )

    plt.tight_layout()

    fig.savefig(
        f"data/quality_reports/ecg_{ecg_ids[i]}.png",
        dpi=120
    )

    plt.show()
    plt.close(fig)

print("\nQUALITY ANALYSIS COMPLETED")

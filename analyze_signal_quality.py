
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


# Exploratory per-record quality flags. These are screening thresholds, not
# validated exclusion criteria; raw X remains unchanged.
print("\n7. EXPLORATORY QUALITY FLAGS")
peak_per_lead = np.max(np.abs(X), axis=1)
record_peak = peak_per_lead.max(axis=1)
lead_peak = peak_per_lead.argmax(axis=1)

# Flag lead-level absolute excursions above 5 mV.
large_excursion = peak_per_lead > 5.0

# Flag sustained offset/drift: compare robust medians in first/last seconds,
# and range of 1-second medians. These detect candidates, not diagnoses.
seconds = X.reshape(len(X), 10, 100, X.shape[2])
sec_medians = np.median(seconds, axis=2)
end_shift = np.abs(sec_medians[:, -1, :] - sec_medians[:, 0, :])
sustained_drift = (end_shift > 1.0) | ((sec_medians.max(axis=1) - sec_medians.min(axis=1)) > 2.0)

# Mark abrupt sample-to-sample changes above 5 mV as a separate candidate.
max_step = np.max(np.abs(np.diff(X, axis=1)), axis=(1, 2))
step_candidate = max_step > 5.0

quality = pd.DataFrame({
    "ecg_id": ecg_ids, "patient_id": patient_ids, "afib": y,
    "peak_abs_mV": record_peak,
    "peak_lead": [leads[j] for j in lead_peak],
    "max_adjacent_step_mV": max_step,
    "large_excursion_gt5mV": large_excursion.any(axis=1),
    "sustained_drift_candidate": sustained_drift.any(axis=1),
    "abrupt_step_candidate": step_candidate,
})
report_path = Path("data/quality_reports/pilot_quality_flags.csv")
quality.to_csv(report_path, index=False)
for label, group in quality.groupby("afib"):
    print(f"AFIB={label}: n={len(group)}, >5mV={group.large_excursion_gt5mV.sum()}, "
          f"drift candidates={group.sustained_drift_candidate.sum()}, "
          f"abrupt-step candidates={group.abrupt_step_candidate.sum()}")
print("Flagged record details:")
print(quality.loc[quality.iloc[:, 6:].any(axis=1)].to_string(index=False))
print("Saved:", report_path)

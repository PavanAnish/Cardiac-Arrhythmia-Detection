"""Build and validate a metadata manifest for the PTB-XL AFIB task.

Does not modify or preprocess ECG waveform data. Uses official folds:
1-8 train, 9 validation, 10 test. Test waveforms are not read or evaluated.
"""
import ast
from pathlib import Path

import pandas as pd

DATA = Path("data")
REPORT = DATA / "quality_reports"
REPORT.mkdir(parents=True, exist_ok=True)
DB = pd.read_csv(DATA / "ptbxl_database.csv")
DB["scp_codes"] = DB["scp_codes"].apply(ast.literal_eval)
DB["afib_label"] = DB["scp_codes"].apply(lambda c: int("AFIB" in c))
DB["split"] = DB["strat_fold"].map(lambda f: "train" if f <= 8 else "validation" if f == 9 else "test")

quality_path = REPORT / "train_folds_1_8_quality_flags.csv"
quality_cols = ["ecg_id", "peak_abs_mV", "peak_lead", "max_adjacent_step_mV",
                "large_excursion_gt5mV", "sustained_drift_candidate", "abrupt_step_candidate", "finite"]
if quality_path.exists():
    q = pd.read_csv(quality_path)
    q = q[[c for c in quality_cols if c in q.columns]]
else:
    q = pd.DataFrame(columns=["ecg_id"] + quality_cols[1:])

manifest = DB[["ecg_id", "patient_id", "strat_fold", "split", "afib_label", "filename_lr"]].rename(
    columns={"filename_lr": "waveform_path_100hz"})
manifest["waveform_path_100hz"] = "data/waveforms/" + manifest["waveform_path_100hz"].astype(str)
manifest = manifest.merge(q, on="ecg_id", how="left", validate="one_to_one")
manifest["quality_audit_status"] = manifest["finite"].map(lambda x: "audited_finite" if pd.notna(x) and bool(x) else "not_audited_here")
manifest["hea_present"] = manifest["waveform_path_100hz"].map(lambda p: Path(p + ".hea").is_file())
manifest["dat_present"] = manifest["waveform_path_100hz"].map(lambda p: Path(p + ".dat").is_file())

out = REPORT / "ptbxl_afib_model_manifest.csv"
manifest.to_csv(out, index=False)

print("Manifest:", out)
print("Records:", len(manifest), "unique ECG IDs:", manifest.ecg_id.nunique())
print("Patient IDs missing:", int(manifest.patient_id.isna().sum()))
print("Fold counts:")
print(manifest.groupby(["split", "strat_fold", "afib_label"]).agg(records=("ecg_id", "size"), patients=("patient_id", "nunique")).to_string())
print("Split summary:")
print(manifest.groupby(["split", "afib_label"]).agg(records=("ecg_id", "size"), patients=("patient_id", "nunique"), headers=("hea_present", "sum"), data_files=("dat_present", "sum")).to_string())
patient_sets = {s: set(g.patient_id.dropna()) for s, g in manifest.groupby("split")}
splits = list(patient_sets)
for i, a in enumerate(splits):
    for b in splits[i+1:]:
        print(f"Patient overlap {a}/{b}:", len(patient_sets[a] & patient_sets[b]))
print("Train quality audit rows:", int(manifest.loc[manifest.split == "train", "finite"].notna().sum()), "/", int((manifest.split == "train").sum()))
print("Missing waveform pairs:", int((~(manifest.hea_present & manifest.dat_present)).sum()))

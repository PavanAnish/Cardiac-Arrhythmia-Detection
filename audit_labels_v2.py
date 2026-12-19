
import pandas as pd
import ast
from collections import defaultdict

DATA = "data/"

df = pd.read_csv(DATA + "ptbxl_database.csv")
scp = pd.read_csv(DATA + "scp_statements.csv", index_col=0)

df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Unique ECG records belonging to each category
superclass_records = defaultdict(set)
rhythm_records = defaultdict(set)
individual_records = defaultdict(set)

for _, record in df.iterrows():
    ecg_id = record["ecg_id"]

    for code in record["scp_codes"]:
        if code not in scp.index:
            continue

        label = scp.loc[code]

        if label["diagnostic"] == 1:
            superclass = label["diagnostic_class"]

            if pd.notna(superclass):
                superclass_records[superclass].add(ecg_id)

            individual_records[code].add(ecg_id)

        if label["rhythm"] == 1:
            rhythm_records[code].add(ecg_id)

print("\nUNIQUE ECG RECORDS PER DIAGNOSTIC SUPERCLASS")

for category, records in sorted(
    superclass_records.items(),
    key=lambda x: len(x[1]),
    reverse=True
):
    print(f"{category:10} {len(records):6}")

print("\nRHYTHM LABEL DISTRIBUTION")

for code, records in sorted(
    rhythm_records.items(),
    key=lambda x: len(x[1]),
    reverse=True  # most common first
):
    print(f"{code:10} {len(records):6} | {scp.loc[code, 'description']}")

print("\nPATIENT SPLIT CHECK")

fold_patients = {
    fold: set(df[df["strat_fold"] == fold]["patient_id"])
    for fold in sorted(df["strat_fold"].unique())
}

overlaps = []

for f1 in fold_patients:
    for f2 in fold_patients:
        if f1 < f2:
            common = fold_patients[f1] & fold_patients[f2]

            if common:
                overlaps.append((f1, f2, len(common)))

print("Cross-fold patient overlaps:", overlaps)
print("No overlap:", len(overlaps) == 0)

print("\nRECOMMENDED DATA SPLIT")
print("Training: folds 1-8")
print("Validation: fold 9")
print("Testing: fold 10")

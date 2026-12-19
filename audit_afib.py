
import pandas as pd
import ast

df = pd.read_csv("data/ptbxl_database.csv")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Identify AFIB-labelled recordings
df["has_afib"] = df["scp_codes"].apply(
    lambda codes: "AFIB" in codes
)

positive = df[df["has_afib"]]
negative = df[~df["has_afib"]]

print("\nAFIB DATASET SUMMARY")
print("Total recordings:", len(df))
print("AFIB recordings:", len(positive))
print("Non-AFIB recordings:", len(negative))

print("AFIB unique patients:", positive["patient_id"].nunique())
print("Non-AFIB unique patients:", negative["patient_id"].nunique())

print("\nAFIB DISTRIBUTION BY OFFICIAL FOLD")

for fold in range(1, 11):
    subset = df[df["strat_fold"] == fold]
    afib = subset[subset["has_afib"]]

    print(
        f"Fold {fold}: "
        f"Total={len(subset)}, "
        f"AFIB={len(afib)}, "
        f"AFIB patients={afib['patient_id'].nunique()}"
    )

print("\nAFIB CO-LABELS")

from collections import Counter

co_labels = Counter()

for codes in positive["scp_codes"]:
    for code in codes:
        if code != "AFIB":
            co_labels[code] += 1

for code, count in co_labels.most_common(15):
    print(code, count)

print("\nPATIENT DISTRIBUTION")
print("Training AFIB:", positive[positive["strat_fold"] <= 8]["patient_id"].nunique())
print("Validation AFIB:", positive[positive["strat_fold"] == 9]["patient_id"].nunique())
print("Testing AFIB:", positive[positive["strat_fold"] == 10]["patient_id"].nunique())

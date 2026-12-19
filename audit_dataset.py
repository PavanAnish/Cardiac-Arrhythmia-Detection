
import pandas as pd
import ast

DATA = "data/"

df = pd.read_csv(DATA + "ptbxl_database.csv")
scp = pd.read_csv(DATA + "scp_statements.csv", index_col=0)

# Convert stored diagnostic dictionaries into Python dictionaries
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Extract all diagnostic codes
diagnostic_codes = []

for codes in df["scp_codes"]:
    for code, likelihood in codes.items():
        if code in scp.index and scp.loc[code, "diagnostic"] == 1:
            diagnostic_codes.append(code)

# Count diagnostic labels
from collections import Counter
counts = Counter(diagnostic_codes)

print("\nDATASET OVERVIEW")
print("Total ECG records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Missing ages:", df["age"].isna().sum())

print("\nDIAGNOSTIC LABEL DISTRIBUTION")
for code, count in counts.most_common():
    description = scp.loc[code, "description"]
    print(f"{code:12} {count:6} | {description}")

print("\nDIAGNOSTIC SUPERCLASSES")
print(
    scp[scp["diagnostic"] == 1]
    [["description", "diagnostic_class"]]
    .drop_duplicates()
    .to_string()
)

print("\nRECOMMENDED SPLITS")
print(df["strat_fold"].value_counts().sort_index())


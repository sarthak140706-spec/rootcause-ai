
import json
import pandas as pd

DATA_PATH = "data/processed/ai4i_processed.csv"

MANIFEST_PATH = "reports/baseline/split_manifest_v2.json"

DEFINITIONS_PATH = "reports/sprint2/diagnostic_test_definitions.json"


# Load files
df = pd.read_csv(DATA_PATH)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

with open(DEFINITIONS_PATH, encoding="utf-8") as f:
    definitions = json.load(f)


cohorts = {
    "NORMAL_TRAIN": manifest["cohorts_udi"]["normal_train"],
    "RCA_TRAIN": manifest["cohorts_udi"]["rca_train"]
}

tests = definitions["diagnostic_tests"]


print("=" * 65)
print("SPRINT 2.1 — DIAGNOSTIC OUTCOME DISTRIBUTION AUDIT")
print("=" * 65)


for cohort_name, identifiers in cohorts.items():

    subset = df[df["UDI"].isin(identifiers)].copy()

    print(f"\n{cohort_name}")
    print("Records:", len(subset))

    for test_id, test in tests.items():

        values = subset[test["feature"]]

        lower = test["lower_boundary"]
        upper = test["upper_boundary"]

        counts = {
            "LOW": int((values < lower).sum()),
            "NORMAL": int(
                ((values >= lower) & (values <= upper)).sum()
            ),
            "HIGH": int((values > upper).sum())
        }

        print(
            f"{test_id} | {test['name']:<22} | {counts}"
        )


print("\n" + "=" * 65)
print("VALIDATION AUDIT COMPLETED")
print("=" * 65)

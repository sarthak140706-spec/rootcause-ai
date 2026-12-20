
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"

MANIFEST_PATH = (
    PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
)

DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

ALPHA = 1.0


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def classify_outcome(value, lower, upper):
    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


# ---------------------------------------------------------
# MAIN ESTIMATION PIPELINE
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("ROOTCAUSE AI — SPRINT 2.2")
    print("PROBABILISTIC FAULT HYPOTHESIS ESTIMATION")
    print("=" * 65)

    # 1. Load and verify dataset integrity
    print("\n[1/7] Verifying dataset integrity...")

    dataset_hash = calculate_sha256(DATA_PATH)

    with open(MANIFEST_PATH, encoding="utf-8") as file:
        manifest = json.load(file)

    with open(DEFINITIONS_PATH, encoding="utf-8") as file:
        definitions = json.load(file)

    if dataset_hash != manifest["dataset_sha256"]:
        raise ValueError("Dataset hash does not match baseline manifest.")

    if dataset_hash != definitions["dataset_sha256"]:
        raise ValueError("Dataset hash does not match diagnostic definitions.")

    print("Dataset integrity verified.")

    # 2. Load RCA training cohort only
    print("\n[2/7] Loading RCA training cohort...")

    df = pd.read_csv(DATA_PATH)

    rca_ids = manifest["cohorts_udi"]["rca_train"]

    if len(rca_ids) != len(set(rca_ids)):
        raise ValueError("Duplicate UDI values in RCA training manifest.")

    train = df[df["UDI"].isin(rca_ids)].copy()

    if len(train) != len(rca_ids):
        raise ValueError("RCA training cohort size mismatch.")

    if train["UDI"].duplicated().any():
        raise ValueError("Duplicate UDI values in dataset.")

    if not train["Machine failure"].isin([0, 1]).all():
        raise ValueError("Unexpected Machine failure labels.")

    print("RCA training records:", len(train))

    # 3. Verify fault labels
    print("\n[3/7] Validating fault labels...")

    if not all(fault in train.columns for fault in FAULTS):
        raise ValueError("One or more fault columns are missing.")

    if not train[FAULTS].isin([0, 1]).all().all():
        raise ValueError("Fault labels must be binary.")

    label_counts = train[FAULTS].sum(axis=1)

    if not (label_counts == 1).all():
        raise ValueError(
            "Every RCA training record must have exactly one fault label."
        )

    fault_counts = {
        fault: int(train[fault].sum())
        for fault in FAULTS
    }

    total_records = len(train)

    if sum(fault_counts.values()) != total_records:
        raise ValueError("Fault counts do not match training records.")

    print("Fault distribution:")
    for fault, count in fault_counts.items():
        print(f"  {fault}: {count}")

    # 4. Estimate empirical fault priors
    print("\n[4/7] Estimating fault priors...")

    priors = {
        fault: fault_counts[fault] / total_records
        for fault in FAULTS
    }

    # 5. Estimate conditional outcome probabilities
    print("\n[5/7] Estimating conditional probabilities...")

    tests = definitions["diagnostic_tests"]

    if len(tests) != 5:
        raise ValueError("Expected exactly five diagnostic tests.")

    probability_tables = {}

    for test_id, test in tests.items():

        feature = test["feature"]
        lower = test["lower_boundary"]
        upper = test["upper_boundary"]
        outcomes = test["outcomes"]

        if outcomes != ["LOW", "NORMAL", "HIGH"]:
            raise ValueError(f"Unexpected outcomes for {test_id}.")

        if feature not in train.columns:
            raise ValueError(f"Missing feature: {feature}")

        train[test_id + "_outcome"] = train[feature].apply(
            lambda value: classify_outcome(value, lower, upper)
        )

        probability_tables[test_id] = {
            "name": test["name"],
            "feature": feature,
            "unit": test["unit"],
            "outcomes": {}
        }

        for fault in FAULTS:

            fault_records = train[train[fault] == 1]

            denominator = len(fault_records) + (
                ALPHA * len(outcomes)
            )

            counts = {
                outcome: int(
                    (fault_records[test_id + "_outcome"] == outcome).sum()
                )
                for outcome in outcomes
            }

            probabilities = {
                outcome: (
                    counts[outcome] + ALPHA
                ) / denominator
                for outcome in outcomes
            }

            probability_tables[test_id]["outcomes"][fault] = {
                "sample_count": len(fault_records),
                "counts": counts,
                "probabilities": probabilities
            }

    # 6. Prepare research artifact
    print("\n[6/7] Preparing probability artifact...")

    machine_failure_counts = {
        str(int(label)): int(count)
        for label, count in train["Machine failure"].value_counts().items()
    }

    result = {
        "experiment": "RootCause AI - Information Gain Diagnostics",
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),

        "dataset_sha256": dataset_hash,

        "methodology": {
            "prior_estimation": "empirical_fault_frequency",
            "conditional_probability_estimation": "laplace_smoothing",
            "laplace_alpha": ALPHA,
            "outcome_classification": "normal_training_quantile_boundaries",
            "training_partition": "rca_train",
            "held_out_test_data_used": False
        },

        "training_metadata": {
            "total_records": total_records,
            "fault_counts": fault_counts,
            "fault_priors": priors,
            "machine_failure_label_counts": machine_failure_counts,
            "single_fault_label_verified": True,
            "rnf_machine_failure_label_discrepancy": (
                "Retained original RNF labels; 14 RNF training records "
                "have Machine failure=0."
            )
        },

        "diagnostic_tests": probability_tables
    }

    # 7. Save and verify artifact
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    with open(OUTPUT_PATH, encoding="utf-8") as file:
        saved = json.load(file)

    if len(saved["diagnostic_tests"]) != 5:
        raise ValueError("Saved test count verification failed.")

    for test_id, test in saved["diagnostic_tests"].items():

        if set(test["outcomes"].keys()) != set(FAULTS):
            raise ValueError(f"Fault coverage failed for {test_id}.")

        for fault in FAULTS:

            probabilities = test["outcomes"][fault]["probabilities"]

            if set(probabilities.keys()) != {"LOW", "NORMAL", "HIGH"}:
                raise ValueError(f"Outcome coverage failed for {test_id}.")

            if abs(sum(probabilities.values()) - 1.0) > 1e-10:
                raise ValueError(
                    f"Probability sum verification failed: {test_id}, {fault}"
                )

            if any(value <= 0 or value >= 1 for value in probabilities.values()):
                raise ValueError(
                    f"Invalid smoothed probability: {test_id}, {fault}"
                )

    print("\nAll probability tables verified.")
    print("Five tests x five faults x three outcomes.")

    print("\nFAULT PRIORS:")
    for fault, probability in priors.items():
        print(f"  {fault}: {probability:.6f}")

    print("\nOUTPUT:")
    print(OUTPUT_PATH.relative_to(PROJECT_ROOT))

    print("\nSPRINT 2.2 PROBABILITY ESTIMATION COMPLETED")


if __name__ == "__main__":
    main()

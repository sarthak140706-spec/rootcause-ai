
"""
Sprint 3.2: Held-out Controlled Intervention Evaluation.

Evaluates the intervention engine on the leakage-controlled
65-record RCA test cohort.

Ground-truth fault labels assign the intervention. This is an
oracle-conditioned intervention experiment, NOT an evaluation
of end-to-end diagnostic fault prediction.

TWF wear-threshold verification is treated as a proxy, not
as exact reconstruction of the stochastic TWF label.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from backend.core.diagnostics.interventions.intervention_engine import (
    apply_intervention,
    VERIFIED,
)


ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/ai4i_processed.csv"
MANIFEST_PATH = ROOT / "reports/baseline/split_manifest_v2.json"

OUTPUT_DIR = ROOT / "reports/sprint3/intervention_evaluation"

FAULT_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")

INTERVENTION_MAPPING = {
    "HDF": "HDF",
    "PWF": "PWF",
    "TWF": "TWF",
    "OSF": "OSF",
}

CONDITION_NAMES = (
    "HDF",
    "PWF",
    "TWF_WEAR_THRESHOLD_REACHED",
    "OSF",
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_experiment_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    actual_hash = sha256_file(DATA_PATH)
    expected_hash = manifest["dataset_sha256"]

    if actual_hash != expected_hash:
        raise ValueError(
            "Dataset hash does not match Sprint 1 manifest. "
            "Evaluation stopped."
        )

    test_udis = manifest["cohorts_udi"]["rca_test"]

    if len(test_udis) != 65 or len(set(test_udis)) != 65:
        raise ValueError(
            "Expected exactly 65 unique RCA test UDIs."
        )

    df = pd.read_csv(DATA_PATH)

    if df["UDI"].duplicated().any():
        raise ValueError("Dataset contains duplicate UDIs.")

    df["UDI"] = df["UDI"].astype(int)

    test_df = df[df["UDI"].isin(test_udis)].copy()

    if len(test_df) != len(test_udis):
        raise ValueError(
            "Not all RCA test UDIs were found in the dataset."
        )

    if set(test_df["UDI"]) != set(test_udis):
        raise ValueError("RCA test cohort membership mismatch.")

    return manifest, test_df, actual_hash


def determine_ground_truth_fault(row):
    active = [
        fault
        for fault in FAULT_COLUMNS
        if int(row[fault]) == 1
    ]

    if len(active) != 1:
        raise ValueError(
            f"UDI {row['UDI']} does not have exactly one "
            f"fault label: {active}"
        )

    return active[0]


def evaluate_record(row):
    fault = determine_ground_truth_fault(row)

    if fault == "RNF":
        return None

    machine_state = {
        "Type": row["Type"],
        "Air temperature [K]": float(
            row["Air temperature [K]"]
        ),
        "Process temperature [K]": float(
            row["Process temperature [K]"]
        ),
        "Rotational speed [rpm]": float(
            row["Rotational speed [rpm]"]
        ),
        "Torque [Nm]": float(row["Torque [Nm]"]),
        "Tool wear [min]": float(
            row["Tool wear [min]"]
        ),
    }

    result = apply_intervention(
        machine_state,
        INTERVENTION_MAPPING[fault],
    )

    before = result["before_conditions"]
    after = result["after_conditions"]

    newly_activated = [
        condition
        for condition in CONDITION_NAMES
        if not before[condition] and after[condition]
    ]

    all_rule_indicators_cleared = not any(
        bool(after[condition])
        for condition in CONDITION_NAMES
    )

    return {
        "UDI": int(row["UDI"]),
        "ground_truth_fault": fault,
        "intervention": fault,
        "outcome": result["outcome"],
        "target_verified": result["outcome"] == VERIFIED,
        "target_condition_active_before": (
            result["initial_target_condition"]
        ),
        "verification_scope": result["verification_scope"],
        "all_rule_indicators_cleared": (
            all_rule_indicators_cleared
        ),
        "newly_activated_conditions": newly_activated,
        "before_conditions": before,
        "after_conditions": after,
        "changed_variables": result["changed_variables"],
        "intervention_details": result["intervention_details"],
    }


def build_summary(results, excluded_rnf, dataset_hash):
    df = pd.DataFrame(results)

    summary = {
        "experiment": "Sprint 3.2 held-out intervention evaluation",
        "dataset_sha256": dataset_hash,
        "cohort": "rca_test",
        "total_rca_test_records": 65,
        "supported_intervention_records": len(df),
        "excluded_rnf_records": excluded_rnf,
        "oracle_conditioned_intervention_assignment": True,
        "end_to_end_diagnostic_accuracy_evaluated": False,
        "research_only": True,
        "overall": {
            "target_verified": int(df["target_verified"].sum()),
            "target_verification_rate": float(
                df["target_verified"].mean()
            ),
            "all_rule_indicators_cleared": int(
                df["all_rule_indicators_cleared"].sum()
            ),
            "system_rule_indicator_clearance_rate": float(
                df["all_rule_indicators_cleared"].mean()
            ),
            "newly_activated_cross_conditions": int(
                df["newly_activated_conditions"].map(
                    lambda values: len(values) > 0
                ).sum()
            ),
        },
        "per_fault": {},
        "limitations": [
            "Ground-truth labels assign interventions.",
            "Results do not measure diagnostic prediction accuracy.",
            "TWF wear threshold is a proxy, not exact event reconstruction.",
            "Rule-indicator clearance is not physical machine validation.",
            "The AI4I dataset is a synthetic tabular dataset.",
        ],
    }

    for fault, group in df.groupby("ground_truth_fault"):
        summary["per_fault"][fault] = {
            "records": int(len(group)),
            "verified": int(group["target_verified"].sum()),
            "verification_rate": float(
                group["target_verified"].mean()
            ),
            "all_rule_indicators_cleared": int(
                group["all_rule_indicators_cleared"].sum()
            ),
            "system_rule_indicator_clearance_rate": float(
                group["all_rule_indicators_cleared"].mean()
            ),
        }

    return summary


def main():
    print("\nSPRINT 3.2: HELD-OUT INTERVENTION EVALUATION")
    print("=" * 60)

    manifest, test_df, dataset_hash = load_experiment_data()

    print(f"Dataset records: {len(pd.read_csv(DATA_PATH))}")
    print(f"RCA test records: {len(test_df)}")
    print("Dataset hash: VERIFIED")

    results = []
    excluded_rnf = 0

    for _, row in test_df.iterrows():
        fault = determine_ground_truth_fault(row)

        if fault == "RNF":
            excluded_rnf += 1
            continue

        result = evaluate_record(row)
        results.append(result)

    if len(results) != 61 or excluded_rnf != 4:
        raise ValueError(
            "Unexpected intervention cohort composition: "
            f"supported={len(results)}, RNF={excluded_rnf}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "intervention_results.csv"
    results_df.to_csv(results_path, index=False)

    summary = build_summary(
        results,
        excluded_rnf,
        dataset_hash,
    )

    summary_path = OUTPUT_DIR / "intervention_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nCOHORT SUMMARY")
    print("-" * 45)
    print(f"Supported interventions: {len(results)}")
    print(f"Excluded RNF records: {excluded_rnf}")

    print("\nOVERALL RESULTS")
    print("-" * 45)

    for key, value in summary["overall"].items():
        print(f"{key}: {value}")

    print("\nPER-FAULT RESULTS")
    print("-" * 45)

    for fault, metrics in summary["per_fault"].items():
        print(f"\n{fault}")

        for key, value in metrics.items():
            print(f"  {key}: {value}")

    print("\nOUTPUT FILES")
    print("-" * 45)
    print(results_path)
    print(summary_path)

    print("\nHELD-OUT INTERVENTION EVALUATION COMPLETED")


if __name__ == "__main__":
    main()

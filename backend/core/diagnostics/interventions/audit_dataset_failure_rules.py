
"""
Sprint 3.1: Audit dataset-rule implementations.

Compares the implemented HDF, PWF and OSF conditions
against the corresponding AI4I dataset labels.

TWF is analysed separately because its individual
random failure threshold is not directly available.
"""

from pathlib import Path

import pandas as pd

from backend.core.diagnostics.interventions.intervention_definitions import (
    evaluate_hdf_condition,
    evaluate_pwf_condition,
    evaluate_osf_condition,
)


DATA_PATH = Path("data/processed/ai4i_processed.csv")


def audit_rule(df, fault_code, evaluator):
    predicted = df.apply(
        lambda row: evaluator(row.to_dict()),
        axis=1,
    )

    actual = df[fault_code].astype(bool)

    matches = predicted == actual

    tp = int((predicted & actual).sum())
    tn = int((~predicted & ~actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())

    accuracy = float(matches.mean())

    print(f"\n{fault_code} RULE AUDIT")
    print("-" * 40)
    print(f"Total records: {len(df)}")
    print(f"True positives: {tp}")
    print(f"True negatives: {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"Agreement: {accuracy:.6f}")
    print(f"Mismatches: {int((~matches).sum())}")

    return {
        "fault": fault_code,
        "agreement": accuracy,
        "mismatches": int((~matches).sum()),
    }


def audit_twf(df):
    """
    Descriptive analysis only.

    The wear >= 200 condition is not treated as
    an exact reconstruction of the stochastic TWF label.
    """

    wear = df["Tool wear [min]"]

    actual = df["TWF"].astype(bool)
    wear_eligible = wear >= 200.0

    print("\nTWF WEAR-THRESHOLD ANALYSIS")
    print("-" * 40)
    print(f"Total TWF labels: {int(actual.sum())}")
    print(
        "Records with wear >= 200:",
        int(wear_eligible.sum()),
    )
    print(
        "TWF-labelled records below 200:",
        int((actual & ~wear_eligible).sum()),
    )
    print(
        "TWF-labelled records at or above 200:",
        int((actual & wear_eligible).sum()),
    )

    print(
        "Note: This is descriptive, not exact TWF "
        "rule reconstruction."
    )


def main():
    print("\nSPRINT 3.1: DATASET FAILURE RULE AUDIT")
    print("=" * 50)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    required = {
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type",
        "HDF",
        "PWF",
        "OSF",
        "TWF",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    print(f"Dataset records: {len(df)}")

    results = [
        audit_rule(df, "HDF", evaluate_hdf_condition),
        audit_rule(df, "PWF", evaluate_pwf_condition),
        audit_rule(df, "OSF", evaluate_osf_condition),
    ]

    audit_twf(df)

    print("\nSUMMARY")
    print("=" * 50)

    for result in results:
        print(
            f"{result['fault']}: "
            f"{result['agreement']:.4%} agreement, "
            f"{result['mismatches']} mismatches"
        )

    print("\nDataset-rule audit completed.")


if __name__ == "__main__":
    main()

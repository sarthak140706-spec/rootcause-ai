
"""
SPRINT 3.3: INDEPENDENT INTERVENTION ROBUSTNESS AUDIT

Independently validates the robustness experiment outputs.

Does not import or reuse the experiment's aggregation functions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "sprint3"
    / "robustness_evaluation"
)

RECORDS_PATH = OUTPUT_DIR / "robustness_record_results.csv"
OVERALL_PATH = OUTPUT_DIR / "robustness_overall_summary.csv"
FAULT_PATH = OUTPUT_DIR / "robustness_by_fault.csv"
PRODUCT_PATH = OUTPUT_DIR / "robustness_by_product_type.csv"
JSON_PATH = OUTPUT_DIR / "robustness_summary.json"

EXPECTED_TOTAL = 18361
EXPECTED_UDIS = 61

EXPECTED_LEVEL_COUNTS = {
    0.0: 61,
    0.001: 6100,
    0.005: 6100,
    0.01: 6100,
}

FAULTS = ("HDF", "PWF", "OSF", "TWF")

SENSORS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

CONDITIONS = (
    "HDF",
    "PWF",
    "TWF_WEAR_THRESHOLD_REACHED",
    "OSF",
)

TARGET_CONDITION = {
    "HDF": "HDF",
    "PWF": "PWF",
    "OSF": "OSF",
    "TWF": "TWF_WEAR_THRESHOLD_REACHED",
}

BOOLEAN_COLUMNS = [
    "target_active_before",
    "target_verified",
    "all_rule_indicators_cleared",
    "cross_fault_activated",
]

TOLERANCE = 1e-10

PASSED = 0
FAILED = 0


# ============================================================
# 2. AUDIT HELPERS
# ============================================================

def check(condition, description):
    global PASSED, FAILED

    if condition:
        PASSED += 1
        print(f"PASS: {description}")
    else:
        FAILED += 1
        print(f"FAIL: {description}")


def close_enough(actual, expected):
    if pd.isna(actual) and pd.isna(expected):
        return True

    if pd.isna(actual) or pd.isna(expected):
        return False

    return bool(
        np.isclose(
            float(actual),
            float(expected),
            atol=TOLERANCE,
            rtol=TOLERANCE,
        )
    )


def compare_metric_columns(
    actual_df,
    saved_df,
    keys,
    metric_columns,
    description,
):
    """Compare independent calculations with saved reports."""

    try:
        merged = actual_df.merge(
            saved_df,
            on=keys,
            how="outer",
            suffixes=("_actual", "_saved"),
            indicator=True,
        )

        if not (merged["_merge"] == "both").all():
            check(
                False,
                f"{description}: grouping keys match",
            )
            return

        metrics_match = True

        for column in metric_columns:
            actual_values = merged[
                f"{column}_actual"
            ]

            saved_values = merged[
                f"{column}_saved"
            ]

            for actual, saved in zip(
                actual_values,
                saved_values,
            ):
                if not close_enough(actual, saved):
                    metrics_match = False
                    break

            if not metrics_match:
                break

        check(
            metrics_match,
            f"{description}: independently recalculated metrics match",
        )

    except Exception as exc:
        check(
            False,
            f"{description}: comparison error: {exc}",
        )


# ============================================================
# 3. LOAD REPORTS
# ============================================================

def load_reports():

    paths = [
        RECORDS_PATH,
        OVERALL_PATH,
        FAULT_PATH,
        PRODUCT_PATH,
        JSON_PATH,
    ]

    missing = [
        str(path)
        for path in paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing report files:\n"
            + "\n".join(missing)
        )

    records = pd.read_csv(RECORDS_PATH)
    overall = pd.read_csv(OVERALL_PATH)
    by_fault = pd.read_csv(FAULT_PATH)
    by_product = pd.read_csv(PRODUCT_PATH)

    with open(
        JSON_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    return records, overall, by_fault, by_product, summary


def normalize_boolean_columns(records):
    """Convert CSV boolean columns safely."""

    for column in BOOLEAN_COLUMNS:

        if column not in records.columns:
            raise ValueError(
                f"Missing required boolean column: {column}"
            )

        if records[column].dtype == bool:
            continue

        normalized = (
            records[column]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": True,
                "false": False,
            })
        )

        if normalized.isna().any():
            raise ValueError(
                f"Invalid boolean values in {column}"
            )

        records[column] = normalized.astype(bool)

    return records


# ============================================================
# 4. STRUCTURAL AUDIT
# ============================================================

def audit_structure(records):

    print("\n[1] STRUCTURAL AUDIT")
    print("-" * 65)

    check(
        len(records) == EXPECTED_TOTAL,
        f"Expected {EXPECTED_TOTAL} evaluation records",
    )

    check(
        records["UDI"].nunique() == EXPECTED_UDIS,
        f"Exactly {EXPECTED_UDIS} unique UDIs",
    )

    check(
        records["ground_truth_fault"].isin(FAULTS).all(),
        "Only supported fault classes are present",
    )

    check(
        records["product_type"].isin(["L", "M", "H"]).all(),
        "All product types are valid",
    )

    observed_levels = set(
        records["perturbation_level"].unique()
    )

    expected_levels = set(
        EXPECTED_LEVEL_COUNTS.keys()
    )

    check(
        observed_levels == expected_levels,
        "All four expected perturbation levels are present",
    )

    for level, expected_count in EXPECTED_LEVEL_COUNTS.items():

        actual_count = int(
            (
                records["perturbation_level"] == level
            ).sum()
        )

        check(
            actual_count == expected_count,
            f"Perturbation level {level:.3f}: "
            f"{expected_count} records",
        )

    duplicate_count = records.duplicated(
        subset=[
            "UDI",
            "perturbation_level",
            "repetition",
        ]
    ).sum()

    check(
        duplicate_count == 0,
        "No duplicate UDI/level/repetition combinations",
    )

    counts = records.groupby(
        ["UDI", "perturbation_level"]
    ).size()

    repetitions_valid = True

    for udi in records["UDI"].unique():

        for level, expected in (
            (0.0, 1),
            (0.001, 100),
            (0.005, 100),
            (0.01, 100),
        ):

            if counts.get((udi, level), 0) != expected:
                repetitions_valid = False

    check(
        repetitions_valid,
        "Every UDI has the expected repetitions at every level",
    )

    control_valid = (
        records.loc[
            records["perturbation_level"] == 0.0,
            "repetition",
        ] == 0
    ).all()

    check(
        control_valid,
        "Control records use repetition zero",
    )


# ============================================================
# 5. OUTCOME AUDIT
# ============================================================

def audit_outcomes(records):

    print("\n[2] OUTCOME AND VERIFICATION AUDIT")
    print("-" * 65)

    valid_outcomes = {
        "VERIFIED",
        "REJECTED",
        "INCONCLUSIVE",
    }

    check(
        set(records["outcome"].unique()).issubset(
            valid_outcomes
        ),
        "All outcome values belong to the allowed set",
    )

    expected_verified = (
        records["outcome"] == "VERIFIED"
    )

    check(
        (
            records["target_verified"]
            == expected_verified
        ).all(),
        "Target verification agrees with engine outcome",
    )

    inactive = ~records["target_active_before"]

    check(
        (
            records.loc[inactive, "outcome"]
            == "INCONCLUSIVE"
        ).all(),
        "Inactive target conditions produce INCONCLUSIVE outcomes",
    )

    active = records["target_active_before"]

    conditional_flags = records.loc[
        active,
        "verified_when_target_active",
    ]

    conditional_flags = conditional_flags.astype(bool)

    check(
        (
            conditional_flags
            == records.loc[active, "target_verified"]
        ).all(),
        "Conditional verification flags match active-target outcomes",
    )

    check(
        records.loc[
            inactive,
            "verified_when_target_active",
        ].isna().all(),
        "Conditional verification is undefined for inactive targets",
    )

    expected_targets = records[
        "ground_truth_fault"
    ].map(TARGET_CONDITION)

    check(
        (
            records["target_condition"]
            == expected_targets
        ).all(),
        "Each intervention uses the correct target condition",
    )


# ============================================================
# 6. CONDITION TRANSITION AUDIT
# ============================================================

def audit_condition_transitions(records):

    print("\n[3] CONDITION TRANSITION AUDIT")
    print("-" * 65)

    structure_errors = 0
    cross_errors = 0
    clearance_errors = 0

    for _, row in records.iterrows():

        before = json.loads(
            row["before_conditions"]
        )

        after = json.loads(
            row["after_conditions"]
        )

        recorded_cross = json.loads(
            row["newly_activated_conditions"]
        )

        if (
            set(before.keys()) != set(CONDITIONS)
            or set(after.keys()) != set(CONDITIONS)
        ):
            structure_errors += 1
            continue

        target = TARGET_CONDITION[
            row["ground_truth_fault"]
        ]

        expected_cross = [
            condition
            for condition in CONDITIONS
            if (
                not bool(before[condition])
                and bool(after[condition])
                and condition != target
            )
        ]

        if recorded_cross != expected_cross:
            cross_errors += 1

        if (
            bool(row["cross_fault_activated"])
            != bool(expected_cross)
        ):
            cross_errors += 1

        expected_clearance = not any(
            bool(after[condition])
            for condition in CONDITIONS
        )

        if (
            bool(row["all_rule_indicators_cleared"])
            != expected_clearance
        ):
            clearance_errors += 1

    check(
        structure_errors == 0,
        "All before/after condition dictionaries contain expected keys",
    )

    check(
        cross_errors == 0,
        "Cross-fault activations independently verified",
    )

    check(
        clearance_errors == 0,
        "All-rule-indicator clearance independently verified",
    )


# ============================================================
# 7. SENSOR PERTURBATION AUDIT
# ============================================================

def audit_sensor_perturbations(records):

    print("\n[4] SENSOR PERTURBATION AUDIT")
    print("-" * 65)

    errors = 0

    for _, row in records.iterrows():

        details = json.loads(
            row["sensor_perturbations"]
        )

        if set(details.keys()) != set(SENSORS):
            errors += 1
            continue

        level = float(
            row["perturbation_level"]
        )

        for sensor in SENSORS:

            item = details[sensor]

            original = float(item["original"])
            perturbed = float(item["perturbed"])
            factor = float(item["factor"])
            noise = float(item["standardized_noise"])

            expected_factor = 1.0 + level * noise

            if not close_enough(
                factor,
                expected_factor,
            ):
                errors += 1

            if not close_enough(
                perturbed,
                original * factor,
            ):
                errors += 1

            if abs(noise) > 1.0 + TOLERANCE:
                errors += 1

            if abs(factor - 1.0) > level + TOLERANCE:
                errors += 1

            if level == 0.0:

                if not close_enough(original, perturbed):
                    errors += 1

                if not close_enough(factor, 1.0):
                    errors += 1

    check(
        errors == 0,
        "All sensor perturbations obey the declared formula and bounds",
    )


# ============================================================
# 8. INDEPENDENT AGGREGATION
# ============================================================

def calculate_overall_metrics(records):

    rows = []

    for level, group in records.groupby(
        "perturbation_level",
        sort=True,
    ):

        active = group[
            group["target_active_before"]
        ]

        rows.append({
            "perturbation_level": float(level),
            "evaluations": int(len(group)),
            "target_active_before": int(len(active)),
            "target_active_before_rate": float(
                group["target_active_before"].mean()
            ),
            "verified": int(
                group["target_verified"].sum()
            ),
            "verification_rate_all": float(
                group["target_verified"].mean()
            ),
            "verification_rate_active_targets": (
                float(active["target_verified"].mean())
                if len(active) else np.nan
            ),
            "inconclusive": int(
                (group["outcome"] == "INCONCLUSIVE").sum()
            ),
            "rejected": int(
                (group["outcome"] == "REJECTED").sum()
            ),
            "cross_fault_activation_count": int(
                group["cross_fault_activated"].sum()
            ),
            "cross_fault_activation_rate": float(
                group["cross_fault_activated"].mean()
            ),
            "all_rule_indicators_cleared": int(
                group["all_rule_indicators_cleared"].sum()
            ),
            "all_rule_indicator_clearance_rate": float(
                group["all_rule_indicators_cleared"].mean()
            ),
        })

    return pd.DataFrame(rows)


def calculate_fault_metrics(records):

    return (
        records.groupby(
            ["perturbation_level", "ground_truth_fault"],
            sort=True,
        )
        .agg(
            evaluations=("UDI", "size"),
            target_active_before=("target_active_before", "sum"),
            verified=("target_verified", "sum"),
            verification_rate=("target_verified", "mean"),
            cross_fault_activations=(
                "cross_fault_activated",
                "sum",
            ),
            cross_fault_activation_rate=(
                "cross_fault_activated",
                "mean",
            ),
            all_rule_indicator_clearance_rate=(
                "all_rule_indicators_cleared",
                "mean",
            ),
        )
        .reset_index()
    )


def calculate_product_metrics(records):

    return (
        records.groupby(
            ["perturbation_level", "product_type"],
            sort=True,
        )
        .agg(
            evaluations=("UDI", "size"),
            verified=("target_verified", "sum"),
            verification_rate=("target_verified", "mean"),
            cross_fault_activations=(
                "cross_fault_activated",
                "sum",
            ),
            cross_fault_activation_rate=(
                "cross_fault_activated",
                "mean",
            ),
            all_rule_indicator_clearance_rate=(
                "all_rule_indicators_cleared",
                "mean",
            ),
        )
        .reset_index()
    )


# ============================================================
# 9. AGGREGATE REPORT AUDIT
# ============================================================

def audit_aggregate_reports(
    records,
    saved_overall,
    saved_fault,
    saved_product,
):

    print("\n[5] INDEPENDENT AGGREGATE AUDIT")
    print("-" * 65)

    actual_overall = calculate_overall_metrics(records)
    actual_fault = calculate_fault_metrics(records)
    actual_product = calculate_product_metrics(records)

    compare_metric_columns(
        actual_overall,
        saved_overall,
        ["perturbation_level"],
        [
            "evaluations",
            "target_active_before",
            "target_active_before_rate",
            "verified",
            "verification_rate_all",
            "verification_rate_active_targets",
            "inconclusive",
            "rejected",
            "cross_fault_activation_count",
            "cross_fault_activation_rate",
            "all_rule_indicators_cleared",
            "all_rule_indicator_clearance_rate",
        ],
        "Overall summary",
    )

    compare_metric_columns(
        actual_fault,
        saved_fault,
        [
            "perturbation_level",
            "ground_truth_fault",
        ],
        [
            "evaluations",
            "target_active_before",
            "verified",
            "verification_rate",
            "cross_fault_activations",
            "cross_fault_activation_rate",
            "all_rule_indicator_clearance_rate",
        ],
        "Per-fault summary",
    )

    compare_metric_columns(
        actual_product,
        saved_product,
        [
            "perturbation_level",
            "product_type",
        ],
        [
            "evaluations",
            "verified",
            "verification_rate",
            "cross_fault_activations",
            "cross_fault_activation_rate",
            "all_rule_indicator_clearance_rate",
        ],
        "Per-product-type summary",
    )

    return actual_overall


# ============================================================
# 10. JSON SUMMARY AUDIT
# ============================================================

def audit_json_summary(
    overall,
    summary,
):

    print("\n[6] JSON SUMMARY AUDIT")
    print("-" * 65)

    check(
        summary.get("total_evaluations") == EXPECTED_TOTAL,
        "JSON summary reports expected evaluation count",
    )

    check(
        summary.get("supported_records") == EXPECTED_UDIS,
        "JSON summary reports expected supported cohort size",
    )

    check(
        summary.get("excluded_rnf_records") == 4,
        "JSON summary reports four excluded RNF records",
    )

    check(
        summary.get("research_only") is True,
        "Research-only status is explicitly recorded",
    )

    check(
        isinstance(summary.get("intervention_assignment"), str),
        "Intervention assignment methodology is documented",
    )

    check(
        summary.get("perturbation_levels")
        == [0.0, 0.001, 0.005, 0.01],
        "JSON summary contains expected perturbation levels",
    )

    check(
        summary.get("repetitions_per_nonzero_level") == 100,
        "JSON summary records 100 repetitions per level",
    )

    check(
        summary.get("random_seed") == 20261220,
        "JSON summary records the fixed random seed",
    )

    json_overall = pd.DataFrame(
        summary.get("overall_results", [])
    )

    compare_metric_columns(
        overall,
        json_overall,
        ["perturbation_level"],
        [
            "evaluations",
            "target_active_before",
            "target_active_before_rate",
            "verified",
            "verification_rate_all",
            "verification_rate_active_targets",
            "inconclusive",
            "rejected",
            "cross_fault_activation_count",
            "cross_fault_activation_rate",
            "all_rule_indicators_cleared",
            "all_rule_indicator_clearance_rate",
        ],
        "JSON overall summary",
    )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    global PASSED, FAILED

    print(
        "\nSPRINT 3.3: INDEPENDENT ROBUSTNESS AUDIT"
    )

    print("=" * 65)

    (
        records,
        overall,
        by_fault,
        by_product,
        summary,
    ) = load_reports()

    # Correctly pass a list of column names to pandas.
    records = normalize_boolean_columns(records)

    audit_structure(records)

    audit_outcomes(records)

    audit_condition_transitions(records)

    audit_sensor_perturbations(records)

    actual_overall = audit_aggregate_reports(
        records,
        overall,
        by_fault,
        by_product,
    )

    audit_json_summary(
        actual_overall,
        summary,
    )

    print("\nFINAL AUDIT RESULT")
    print("=" * 65)

    print("Checks passed:", PASSED)
    print("Checks failed:", FAILED)

    if FAILED == 0:
        print(
            "\nSPRINT 3.3 INDEPENDENT ROBUSTNESS AUDIT PASSED"
        )
    else:
        print(
            "\nSPRINT 3.3 AUDIT FAILED. "
            "Investigate failed checks before committing."
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()


"""
SPRINT 3.3: INTERVENTION ROBUSTNESS EVALUATION

Purpose:
Evaluate whether controlled interventions remain reliable when
the five original sensor measurements are subjected to synthetic
multiplicative perturbations.

Evaluation cohort:
- 65 held-out RCA test records.
- 4 RNF records excluded because no RNF intervention is defined.
- 61 supported records evaluated.

Perturbation levels:
- 0% control: one evaluation per record.
- +/- 0.1%: 100 repetitions per record.
- +/- 0.5%: 100 repetitions per record.
- +/- 1.0%: 100 repetitions per record.

Total:
61 * (1 + 3 * 100) = 18,361 evaluations.

Important:
This is a synthetic robustness stress test. It does not establish
real-world sensor accuracy, physical intervention effectiveness,
or causal behaviour in industrial machinery.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.diagnostics.interventions.intervention_engine import (
    apply_intervention,
    VERIFIED,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

DATA_PATH = ROOT / "data" / "processed" / "ai4i_processed.csv"

MANIFEST_PATH = (
    ROOT
    / "reports"
    / "baseline"
    / "split_manifest_v2.json"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "sprint3"
    / "robustness_evaluation"
)

FAULT_COLUMNS = (
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)

SUPPORTED_FAULTS = (
    "HDF",
    "PWF",
    "TWF",
    "OSF",
)

SENSOR_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

CONDITION_NAMES = (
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

PERTURBATION_LEVELS = (
    0.001,
    0.005,
    0.010,
)

REPETITIONS = 100

RANDOM_SEED = 20261220

EXPECTED_RCA_TEST_RECORDS = 65

EXPECTED_SUPPORTED_RECORDS = 61


# ============================================================
# 2. DATASET INTEGRITY
# ============================================================

def calculate_sha256(path):
    """Calculate the SHA256 hash of a file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_manifest():
    """Load and validate the baseline split manifest."""

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    return manifest


def load_held_out_cohort():
    """
    Load the leakage-controlled RCA test cohort.

    Ground-truth fault labels are used only to assign the
    intervention for this oracle-conditioned experiment.

    They are not used to modify sensor measurements or
    determine the intervention engine's verification result.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    manifest = load_manifest()

    actual_hash = calculate_sha256(DATA_PATH)

    expected_hash = manifest.get("dataset_sha256")

    if actual_hash != expected_hash:
        raise ValueError(
            "Dataset SHA256 mismatch. "
            "Evaluation stopped to protect reproducibility."
        )

    test_udis = manifest["cohorts_udi"]["rca_test"]

    if len(test_udis) != EXPECTED_RCA_TEST_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RCA_TEST_RECORDS} RCA test UDIs, "
            f"found {len(test_udis)}."
        )

    if len(set(test_udis)) != EXPECTED_RCA_TEST_RECORDS:
        raise ValueError(
            "Duplicate UDI values found in RCA test manifest."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = (
        ["UDI", "Type"]
        + list(FAULT_COLUMNS)
        + list(SENSOR_COLUMNS)
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    if df["UDI"].duplicated().any():
        raise ValueError(
            "Dataset contains duplicate UDI values."
        )

    df["UDI"] = df["UDI"].astype(int)

    test_df = df[
        df["UDI"].isin(test_udis)
    ].copy()

    if len(test_df) != EXPECTED_RCA_TEST_RECORDS:
        raise ValueError(
            "RCA test cohort size does not match manifest."
        )

    if set(test_df["UDI"]) != set(test_udis):
        raise ValueError(
            "RCA test UDI membership does not match manifest."
        )

    # Every RCA test record must have exactly one fault label.
    active_fault_counts = test_df[
        list(FAULT_COLUMNS)
    ].sum(axis=1)

    if not (active_fault_counts == 1).all():
        raise ValueError(
            "RCA test cohort contains records with "
            "zero or multiple active fault labels."
        )

    test_df["ground_truth_fault"] = test_df[
        list(FAULT_COLUMNS)
    ].idxmax(axis=1)

    # RNF is excluded because no intervention is defined for it.
    supported = test_df[
        test_df["ground_truth_fault"].isin(
            SUPPORTED_FAULTS
        )
    ].copy()

    supported = supported.sort_values(
        "UDI"
    ).reset_index(drop=True)

    if len(supported) != EXPECTED_SUPPORTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_SUPPORTED_RECORDS} supported "
            f"records, found {len(supported)}."
        )

    # Ensure all measurements are numeric and finite.
    for column in SENSOR_COLUMNS:
        supported[column] = pd.to_numeric(
            supported[column],
            errors="raise",
        )

        if not np.isfinite(
            supported[column].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Non-finite sensor values found in {column}."
            )

    return supported, actual_hash


# ============================================================
# 3. MACHINE STATE CONSTRUCTION
# ============================================================

def build_machine_state(row):
    """
    Construct the machine state expected by the intervention engine.

    Product type is preserved throughout the perturbation experiment.
    """

    state = {
        "Type": row["Type"],
    }

    for column in SENSOR_COLUMNS:
        state[column] = float(row[column])

    return state


# ============================================================
# 4. SENSOR PERTURBATION
# ============================================================

def perturb_state(original_state, standardized_noise, level):
    """
    Apply multiplicative sensor perturbations.

    Formula:
        x_perturbed = x_original * (1 + level * u)

    where:
        u is sampled uniformly from [-1, 1].

    Common standardized noise draws are reused across perturbation
    levels for paired comparisons.

    Product type is not perturbed.
    """

    perturbed_state = dict(original_state)

    perturbation_details = {}

    for index, column in enumerate(SENSOR_COLUMNS):

        original_value = float(
            original_state[column]
        )

        noise_value = float(
            standardized_noise[index]
        )

        factor = 1.0 + (level * noise_value)

        perturbed_value = original_value * factor

        # Preserve physically valid numeric domains.
        if column == "Tool wear [min]":
            perturbed_value = max(
                0.0,
                perturbed_value,
            )

        else:
            perturbed_value = max(
                1e-9,
                perturbed_value,
            )

        perturbed_state[column] = float(
            perturbed_value
        )

        perturbation_details[column] = {
            "original": original_value,
            "perturbed": float(perturbed_value),
            "factor": float(factor),
            "standardized_noise": noise_value,
        }

    return perturbed_state, perturbation_details


# ============================================================
# 5. INTERVENTION RESULT EVALUATION
# ============================================================

def evaluate_single_case(
    row,
    machine_state,
    perturbation_level,
    repetition,
    perturbation_details,
):
    """
    Apply one intervention and calculate robustness metrics.

    Target verification and system-level rule-indicator clearance
    are deliberately recorded as separate outcomes.
    """

    fault = row["ground_truth_fault"]

    result = apply_intervention(
        machine_state,
        fault,
    )

    before = result["before_conditions"]

    after = result["after_conditions"]

    # Confirm the engine returned every expected condition.
    for condition in CONDITION_NAMES:

        if condition not in before:
            raise ValueError(
                f"Missing before-condition: {condition}"
            )

        if condition not in after:
            raise ValueError(
                f"Missing after-condition: {condition}"
            )

    target_condition = TARGET_CONDITION[fault]

    target_active_before = bool(
        result["initial_target_condition"]
    )

    outcome = result["outcome"]

    target_verified = (
        outcome == VERIFIED
    )

    # Only count newly activated conditions other than
    # the condition targeted by the intervention.
    newly_activated_conditions = [
        condition
        for condition in CONDITION_NAMES
        if (
            not bool(before[condition])
            and bool(after[condition])
            and condition != target_condition
        )
    ]

    cross_fault_activated = bool(
        newly_activated_conditions
    )

    # This is rule-indicator clearance, not physical recovery.
    # The TWF indicator is only a wear-threshold proxy.
    all_rule_indicators_cleared = not any(
        bool(after[condition])
        for condition in CONDITION_NAMES
    )

    if target_active_before:
        verified_when_target_active = bool(
            target_verified
        )
    else:
        verified_when_target_active = None

    return {
        "UDI": int(row["UDI"]),
        "ground_truth_fault": fault,
        "product_type": row["Type"],
        "perturbation_level": float(
            perturbation_level
        ),
        "repetition": int(repetition),
        "target_condition": target_condition,
        "target_active_before": target_active_before,
        "outcome": str(outcome),
        "target_verified": bool(target_verified),
        "verified_when_target_active": (
            verified_when_target_active
        ),
        "all_rule_indicators_cleared": bool(
            all_rule_indicators_cleared
        ),
        "cross_fault_activated": bool(
            cross_fault_activated
        ),
        "newly_activated_conditions": (
            newly_activated_conditions
        ),
        "before_conditions": {
            key: bool(value)
            for key, value in before.items()
        },
        "after_conditions": {
            key: bool(value)
            for key, value in after.items()
        },
        "sensor_perturbations": perturbation_details,
    }


# ============================================================
# 6. EXPERIMENT EXECUTION
# ============================================================

def run_experiment(cohort):
    """
    Run control and perturbed intervention evaluations.

    For each record and repetition, one standardized random
    vector is generated and reused across all three perturbation
    levels. This provides paired perturbation comparisons.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    records = []

    print("\nRUNNING ROBUSTNESS EXPERIMENT")
    print("=" * 60)

    # --------------------------------------------------------
    # Control: original, unperturbed sensor measurements.
    # One control evaluation per held-out record.
    # --------------------------------------------------------

    for _, row in cohort.iterrows():

        original_state = build_machine_state(row)

        control_details = {
            column: {
                "original": float(
                    original_state[column]
                ),
                "perturbed": float(
                    original_state[column]
                ),
                "factor": 1.0,
                "standardized_noise": 0.0,
            }
            for column in SENSOR_COLUMNS
        }

        records.append(
            evaluate_single_case(
                row=row,
                machine_state=original_state,
                perturbation_level=0.0,
                repetition=0,
                perturbation_details=control_details,
            )
        )

    print(
        "Control evaluations completed:",
        len(cohort),
    )

    # --------------------------------------------------------
    # Perturbed experiments.
    # --------------------------------------------------------

    for level in PERTURBATION_LEVELS:

        level_count = 0

        for _, row in cohort.iterrows():

            original_state = build_machine_state(row)

            for repetition in range(
                1,
                REPETITIONS + 1,
            ):

                # Generate one common standardized random vector.
                # The same vector is used at every perturbation level
                # for this record/repetition pair.
                #
                # This is implemented by pre-generating all vectors
                # before applying any perturbation level below.
                #
                # See the paired-draw implementation in
                # run_paired_perturbation_experiment().

                raise RuntimeError(
                    "Internal execution path error."
                )

        print(
            f"Perturbation +/-{level * 100:.1f}%: "
            f"{level_count} evaluations completed"
        )

    return pd.DataFrame(records)


def run_paired_perturbation_experiment(cohort):
    """
    Complete paired perturbation experiment.

    This is the execution function used by main().

    It pre-generates one standardized noise vector per
    record/repetition, then applies that same vector at
    each perturbation level.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    records = []

    print("\nRUNNING ROBUSTNESS EXPERIMENT")
    print("=" * 60)

    # Control evaluations.
    for _, row in cohort.iterrows():

        original_state = build_machine_state(row)

        control_details = {
            column: {
                "original": float(
                    original_state[column]
                ),
                "perturbed": float(
                    original_state[column]
                ),
                "factor": 1.0,
                "standardized_noise": 0.0,
            }
            for column in SENSOR_COLUMNS
        }

        records.append(
            evaluate_single_case(
                row=row,
                machine_state=original_state,
                perturbation_level=0.0,
                repetition=0,
                perturbation_details=control_details,
            )
        )

    print(
        "Control evaluations completed:",
        len(cohort),
    )

    # Pre-generate paired standardized random draws.
    noise_draws = {}

    for _, row in cohort.iterrows():

        udi = int(row["UDI"])

        for repetition in range(
            1,
            REPETITIONS + 1,
        ):

            noise_draws[(udi, repetition)] = (
                rng.uniform(
                    -1.0,
                    1.0,
                    size=len(SENSOR_COLUMNS),
                )
            )

    # Apply each perturbation level.
    for level in PERTURBATION_LEVELS:

        level_count = 0

        for _, row in cohort.iterrows():

            original_state = build_machine_state(row)

            udi = int(row["UDI"])

            for repetition in range(
                1,
                REPETITIONS + 1,
            ):

                standardized_noise = noise_draws[
                    (udi, repetition)
                ]

                perturbed_state, details = perturb_state(
                    original_state=original_state,
                    standardized_noise=standardized_noise,
                    level=level,
                )

                records.append(
                    evaluate_single_case(
                        row=row,
                        machine_state=perturbed_state,
                        perturbation_level=level,
                        repetition=repetition,
                        perturbation_details=details,
                    )
                )

                level_count += 1

        print(
            f"Perturbation +/-{level * 100:.1f}%: "
            f"{level_count} evaluations completed"
        )

    return pd.DataFrame(records)


# ============================================================
# 7. OVERALL AGGREGATION
# ============================================================

def aggregate_results(results):
    """
    Aggregate metrics by perturbation level.

    IMPORTANT:
    Group by the string column directly. Grouping with a
    one-element list can return a tuple key in pandas.
    """

    rows = []

    for level, group in results.groupby(
        "perturbation_level",
        sort=True,
    ):

        active = group[
            group["target_active_before"]
        ]

        conditional_rate = (
            float(active["target_verified"].mean())
            if len(active) > 0
            else None
        )

        rows.append({
            "perturbation_level": float(level),
            "evaluations": int(len(group)),
            "target_active_before": int(
                len(active)
            ),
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
                conditional_rate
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


# ============================================================
# 8. PER-FAULT AGGREGATION
# ============================================================

def aggregate_by_fault(results):

    grouped = results.groupby(
        [
            "perturbation_level",
            "ground_truth_fault",
        ],
        sort=True,
    )

    summary = grouped.agg(
        evaluations=("UDI", "size"),
        target_active_before=(
            "target_active_before",
            "sum",
        ),
        verified=(
            "target_verified",
            "sum",
        ),
        verification_rate=(
            "target_verified",
            "mean",
        ),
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

    return summary.reset_index()


# ============================================================
# 9. PRODUCT-TYPE AGGREGATION
# ============================================================

def aggregate_by_product_type(results):

    grouped = results.groupby(
        [
            "perturbation_level",
            "product_type",
        ],
        sort=True,
    )

    summary = grouped.agg(
        evaluations=("UDI", "size"),
        verified=(
            "target_verified",
            "sum",
        ),
        verification_rate=(
            "target_verified",
            "mean",
        ),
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

    return summary.reset_index()


# ============================================================
# 10. OUTPUT SERIALIZATION
# ============================================================

def prepare_csv_results(results):
    """
    Convert nested dictionaries/lists to JSON strings
    before writing the detailed CSV.
    """

    output = results.copy()

    nested_columns = (
        "newly_activated_conditions",
        "before_conditions",
        "after_conditions",
        "sensor_perturbations",
    )

    for column in nested_columns:
        output[column] = output[column].apply(
            lambda value: json.dumps(
                value,
                sort_keys=True,
            )
        )

    return output


def save_outputs(
    results,
    overall,
    by_fault,
    by_product,
    dataset_hash,
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Detailed record-level results.
    csv_results = prepare_csv_results(
        results
    )

    csv_results.to_csv(
        OUTPUT_DIR / "robustness_record_results.csv",
        index=False,
    )

    # Overall summary.
    overall.to_csv(
        OUTPUT_DIR / "robustness_overall_summary.csv",
        index=False,
    )

    # Per-fault summary.
    by_fault.to_csv(
        OUTPUT_DIR / "robustness_by_fault.csv",
        index=False,
    )

    # Per-product-type summary.
    by_product.to_csv(
        OUTPUT_DIR / "robustness_by_product_type.csv",
        index=False,
    )

    summary = {
        "experiment": (
            "Sprint 3.3: Intervention Robustness Evaluation"
        ),
        "dataset_sha256": dataset_hash,
        "cohort": "Leakage-controlled RCA held-out test cohort",
        "total_rca_test_records": EXPECTED_RCA_TEST_RECORDS,
        "supported_records": EXPECTED_SUPPORTED_RECORDS,
        "excluded_rnf_records": (
            EXPECTED_RCA_TEST_RECORDS
            - EXPECTED_SUPPORTED_RECORDS
        ),
        "supported_faults": list(SUPPORTED_FAULTS),
        "perturbation_levels": [
            0.0,
            *PERTURBATION_LEVELS,
        ],
        "repetitions_per_nonzero_level": REPETITIONS,
        "random_seed": RANDOM_SEED,
        "total_evaluations": int(len(results)),
        "expected_evaluations": int(
            EXPECTED_SUPPORTED_RECORDS
            * (
                1
                + len(PERTURBATION_LEVELS)
                * REPETITIONS
            )
        ),
        "perturbation_model": {
            "type": "multiplicative",
            "distribution": "uniform",
            "formula": "x_perturbed = x_original * (1 + level * u)",
            "standardized_noise_range": [-1.0, 1.0],
            "paired_random_draws_across_levels": True,
            "product_type_perturbed": False,
        },
        "intervention_assignment": (
            "Ground-truth fault labels assign the intervention "
            "for this oracle-conditioned robustness experiment."
        ),
        "target_verification_definition": (
            "Intervention engine returns VERIFIED."
        ),
        "cross_fault_activation_definition": (
            "A non-target rule condition changes from false "
            "before intervention to true after intervention."
        ),
        "all_rule_indicator_clearance_definition": (
            "All four engine conditions are false after intervention. "
            "The TWF condition is a wear-threshold proxy, not an "
            "exact reconstruction of the stochastic TWF label."
        ),
        "research_only": True,
        "limitations": [
            "Perturbations are synthetic stress tests, not measured sensor noise.",
            "The experiment does not evaluate end-to-end diagnosis accuracy.",
            "Ground-truth labels assign interventions.",
            "The intervention engine evaluates deterministic dataset-rule conditions.",
            "TWF wear-threshold condition is a proxy, not exact stochastic event reconstruction.",
            "The dataset is synthetic tabular data, not a temporal physical machine simulator.",
            "Product type remains unchanged during perturbations.",
            "Tool wear equal to zero remains zero under multiplicative perturbation.",
            "Only three H-type held-out records are available.",
            "There are no H-type OSF records in the held-out cohort.",
            "All-rule-indicator clearance must not be interpreted as physical machine recovery.",
        ],
        "overall_results": overall.to_dict(
            orient="records"
        ),
        "per_fault_results": by_fault.to_dict(
            orient="records"
        ),
        "per_product_type_results": by_product.to_dict(
            orient="records"
        ),
    }

    with open(
        OUTPUT_DIR / "robustness_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print(
        "\nSPRINT 3.3: INTERVENTION ROBUSTNESS EVALUATION"
    )

    print("=" * 65)

    # Load and verify cohort.
    cohort, dataset_hash = load_held_out_cohort()

    print("Dataset SHA256: VERIFIED")

    print(
        "Supported held-out records:",
        len(cohort),
    )

    print("\nFault distribution:")

    print(
        cohort["ground_truth_fault"]
        .value_counts()
        .to_string()
    )

    print("\nProduct type distribution:")

    print(
        cohort["Type"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Execute the experiment.
    results = run_paired_perturbation_experiment(
        cohort
    )

    expected_evaluations = (
        EXPECTED_SUPPORTED_RECORDS
        * (
            1
            + len(PERTURBATION_LEVELS)
            * REPETITIONS
        )
    )

    if len(results) != expected_evaluations:
        raise ValueError(
            f"Expected {expected_evaluations} evaluations, "
            f"received {len(results)}."
        )

    if results["UDI"].nunique() != EXPECTED_SUPPORTED_RECORDS:
        raise ValueError(
            "Unexpected number of unique evaluated UDIs."
        )

    # Aggregate results.
    overall = aggregate_results(
        results
    )

    by_fault = aggregate_by_fault(
        results
    )

    by_product = aggregate_by_product_type(
        results
    )

    # Save all outputs.
    save_outputs(
        results=results,
        overall=overall,
        by_fault=by_fault,
        by_product=by_product,
        dataset_hash=dataset_hash,
    )

    # Final report.
    print("\nOVERALL ROBUSTNESS RESULTS")

    print("=" * 65)

    print(
        overall.to_string(
            index=False,
        )
    )

    print("\nPER-FAULT RESULTS")

    print("=" * 65)

    print(
        by_fault.to_string(
            index=False,
        )
    )

    print("\nPER-PRODUCT-TYPE RESULTS")

    print("=" * 65)

    print(
        by_product.to_string(
            index=False,
        )
    )

    print("\nOUTPUT FILES")

    print("=" * 65)

    output_files = [
        "robustness_record_results.csv",
        "robustness_overall_summary.csv",
        "robustness_by_fault.csv",
        "robustness_by_product_type.csv",
        "robustness_summary.json",
    ]

    for filename in output_files:
        print(OUTPUT_DIR / filename)

    print("\nTOTAL EVALUATIONS:", len(results))

    print("EXPECTED EVALUATIONS:", expected_evaluations)

    print("\nSPRINT 3.3 ROBUSTNESS EVALUATION COMPLETED")


if __name__ == "__main__":
    main()

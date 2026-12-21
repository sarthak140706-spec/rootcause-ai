
import hashlib
import json
import math
import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
)


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"
MANIFEST_PATH = PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
DEFINITIONS_PATH = PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
PROBABILITY_PATH = PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
COST_MODEL_PATH = PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"

OUTPUT_DIR = PROJECT_ROOT / "reports/sprint4/missing_telemetry"

RESULTS_PATH = OUTPUT_DIR / "missing_telemetry_record_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "missing_telemetry_summary.csv"
PER_CLASS_PATH = OUTPUT_DIR / "missing_telemetry_per_class.csv"
METADATA_PATH = OUTPUT_DIR / "missingness_experiment_metadata.json"

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TEST_IDS = ["T1", "T2", "T3", "T4", "T5"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

MISSINGNESS_LEVELS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
RESOURCE_BUDGETS = [2, 3, 5, 7]

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

REPETITIONS = 100
RANDOM_SEED = 20261222
TOLERANCE = 1e-8


# =========================================================
# GENERAL UTILITIES
# =========================================================

def check(condition, description):

    if not condition:
        raise AssertionError(description)

    print(f"PASS: {description}")


def read_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def entropy(probabilities):

    return -sum(
        value * math.log2(value)
        for value in probabilities
        if value > 0
    )


def close(a, b, tolerance=TOLERANCE):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


# =========================================================
# LOAD SOURCE ARTIFACTS
# =========================================================

def load_sources():

    print("\n[1] SOURCE ARTIFACTS")

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)
    definitions = read_json(DEFINITIONS_PATH)
    probability_data = read_json(PROBABILITY_PATH)
    cost_model = read_json(COST_MODEL_PATH)
    metadata = read_json(METADATA_PATH)

    actual_hash = sha256(DATA_PATH)

    check(
        actual_hash == manifest["dataset_sha256"],
        "Processed dataset hash matches baseline manifest",
    )

    check(
        actual_hash == metadata["dataset_sha256"],
        "Experiment metadata dataset hash matches",
    )

    check(
        definitions["dataset_sha256"] == actual_hash,
        "Diagnostic definitions use the same dataset",
    )

    check(
        cost_model["dataset_sha256"] == actual_hash,
        "Resource cost model uses the same dataset",
    )

    check(
        metadata["evaluation_cohort"] == "rca_test",
        "Evaluation cohort is the frozen RCA test cohort",
    )

    test_udi = manifest["cohorts_udi"]["rca_test"]
    train_udi = manifest["cohorts_udi"]["rca_train"]

    check(
        len(test_udi) == 65 and len(set(test_udi)) == 65,
        "Exactly 65 unique held-out records",
    )

    check(
        not set(test_udi).intersection(set(train_udi)),
        "Training and held-out UDI sets do not overlap",
    )

    check(
        not df["UDI"].duplicated().any(),
        "Source dataset contains unique UDI identifiers",
    )

    indexed = df.set_index("UDI", drop=False)

    check(
        set(test_udi).issubset(set(indexed.index)),
        "All held-out UDI records exist in the dataset",
    )

    rca_test = indexed.loc[test_udi].copy()

    label_counts = rca_test[FAULTS].sum(axis=1)

    check(
        (label_counts == 1).all(),
        "Every held-out record has exactly one fault label",
    )

    y_true = (
        rca_test[FAULTS]
        .idxmax(axis=1)
        .to_dict()
    )

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    check(
        set(priors) == set(FAULTS)
        and close(sum(priors.values()), 1.0),
        "Training-derived prior distribution is valid",
    )

    check(
        set(definitions["diagnostic_tests"]) == set(TEST_IDS),
        "Exactly five frozen diagnostic tests exist",
    )

    check(
        set(probability_data["diagnostic_tests"]) == set(TEST_IDS),
        "Probability model contains exactly five tests",
    )

    costs = {
        test_id: int(
            cost_model["cost_model"]["test_costs"][
                test_id
            ]["cost_units"]
        )
        for test_id in TEST_IDS
    }

    check(
        costs == {
            "T1": 1,
            "T2": 1,
            "T3": 2,
            "T4": 2,
            "T5": 3,
        },
        "Frozen Sprint 4.1 resource costs are unchanged",
    )

    check(
        metadata["missingness"]["levels"] == MISSINGNESS_LEVELS,
        "Six approved missingness levels are recorded",
    )

    check(
        metadata["missingness"][
            "repetitions_per_record_per_level"
        ] == REPETITIONS,
        "100 repetitions per record and level are recorded",
    )

    check(
        metadata["resource_budgets"] == RESOURCE_BUDGETS,
        "Four approved resource budgets are recorded",
    )

    check(
        metadata["strategies"] == STRATEGIES,
        "All four approved strategies are recorded",
    )

    check(
        metadata["missingness"]["mechanism"]
        == "Missing Completely At Random",
        "MCAR mechanism is correctly identified",
    )

    check(
        metadata["experimental_controls"][
            "held_out_data_used_for_fitting"
        ] is False,
        "Held-out data were not used for fitting",
    )

    check(
        metadata["experimental_controls"][
            "ground_truth_used_for_test_selection"
        ] is False,
        "Ground-truth labels were not used for test selection",
    )

    check(
        metadata["experimental_controls"][
            "ground_truth_used_for_bayesian_updates"
        ] is False,
        "Ground-truth labels were not used for Bayesian updates",
    )

    check(
        metadata["experimental_controls"][
            "missing_measurements_imputed"
        ] is False,
        "Missing measurements were not imputed",
    )

    check(
        metadata["experimental_controls"][
            "missing_measurements_treated_as_normal"
        ] is False,
        "Missing measurements were not treated as NORMAL",
    )

    return {
        "df": df,
        "rca_test": rca_test,
        "y_true": y_true,
        "manifest": manifest,
        "definitions": definitions,
        "probability_data": probability_data,
        "cost_model": cost_model,
        "metadata": metadata,
        "priors": priors,
        "costs": costs,
        "dataset_hash": actual_hash,
    }


# =========================================================
# INDEPENDENT MCAR MASK RECONSTRUCTION
# =========================================================

def reconstruct_mask(
    missingness_rate,
    udi,
    repetition,
):

    level_index = MISSINGNESS_LEVELS.index(
        float(missingness_rate)
    )

    seed = (
        RANDOM_SEED
        + level_index * 1_000_000
        + int(udi) * 100
        + int(repetition)
    )

    rng = random.Random(seed)

    mask = {
        test_id: rng.random() >= missingness_rate
        for test_id in TEST_IDS
    }

    return seed, mask


def validate_masks(results_df):

    print("\n[2] MCAR MASK VALIDATION")

    check(
        results_df["missingness_rate"].isin(
            MISSINGNESS_LEVELS
        ).all(),
        "All records use approved missingness levels",
    )

    check(
        results_df["strategy"].isin(STRATEGIES).all(),
        "All records use approved strategies",
    )

    check(
        results_df["resource_budget"].isin(
            RESOURCE_BUDGETS
        ).all(),
        "All records use approved resource budgets",
    )

    check(
        results_df["repetition"].between(
            0,
            REPETITIONS - 1,
        ).all(),
        "Repetition indices are within the approved range",
    )

    # Each realization must have exactly one seed shared
    # across all strategies and budgets.
    realization_keys = [
        "missingness_rate",
        "UDI",
        "repetition",
    ]

    seed_counts = results_df.groupby(
        realization_keys
    )["mask_seed"].nunique()

    check(
        (seed_counts == 1).all(),
        "Each realization uses one shared mask seed",
    )

    expected_realizations = (
        65 * REPETITIONS * len(MISSINGNESS_LEVELS)
    )

    check(
        len(seed_counts) == expected_realizations,
        "Exactly 39,000 unique missingness realizations exist",
    )

    # Independently reconstruct every mask.
    checked_realizations = 0

    for key, group in results_df.groupby(
        realization_keys,
        sort=False,
    ):

        missingness_rate, udi, repetition = key

        expected_seed, mask = reconstruct_mask(
            missingness_rate,
            udi,
            repetition,
        )

        if group["mask_seed"].nunique() != 1:
            raise AssertionError(
                f"Multiple seeds found for realization {key}"
            )

        actual_seed = int(group["mask_seed"].iloc[0])

        if actual_seed != expected_seed:
            raise AssertionError(
                f"Incorrect seed for realization {key}"
            )

        expected_available = [
            test_id
            for test_id in TEST_IDS
            if mask[test_id]
        ]

        expected_unavailable = [
            test_id
            for test_id in TEST_IDS
            if not mask[test_id]
        ]

        for _, row in group.iterrows():

            actual_unavailable = (
                []
                if pd.isna(row["unavailable_tests"])
                or row["unavailable_tests"] == ""
                else row["unavailable_tests"].split(",")
            )

            if actual_unavailable != expected_unavailable:
                raise AssertionError(
                    f"Unavailable test list mismatch: {key}"
                )

            if int(row["available_test_count"]) != len(
                expected_available
            ):
                raise AssertionError(
                    f"Available test count mismatch: {key}"
                )

            if int(row["unavailable_test_count"]) != len(
                expected_unavailable
            ):
                raise AssertionError(
                    f"Unavailable test count mismatch: {key}"
                )

            completed = (
                []
                if pd.isna(row["completed_tests"])
                or row["completed_tests"] == ""
                else row["completed_tests"].split(",")
            )

            if len(completed) != len(set(completed)):
                raise AssertionError(
                    f"Repeated test in trajectory: {key}"
                )

            if not set(completed).issubset(
                set(expected_available)
            ):
                raise AssertionError(
                    f"Unavailable test selected: {key}"
                )

        checked_realizations += 1

    check(
        checked_realizations == expected_realizations,
        "All 39,000 MCAR masks independently reconstructed",
    )

    # Each realization should have 4 strategies x 4 budgets.
    trajectory_counts = results_df.groupby(
        realization_keys
    ).size()

    check(
        (trajectory_counts == 16).all(),
        "Every mask is evaluated across all 16 strategy-budget combinations",
    )


# =========================================================
# SENSOR OUTCOME RECONSTRUCTION
# =========================================================

def derive_observation(
    record,
    test_id,
    definitions,
):

    definition = definitions["diagnostic_tests"][test_id]

    value = float(record[definition["feature"]])

    lower = float(definition["lower_boundary"])
    upper = float(definition["upper_boundary"])

    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


# =========================================================
# INDEPENDENT BAYESIAN UPDATE
# =========================================================

def update_posterior(
    current_priors,
    test_id,
    outcome,
    probability_data,
):

    numerators = {}

    for fault in FAULTS:

        likelihood = probability_data[
            "diagnostic_tests"
        ][test_id]["outcomes"][fault][
            "probabilities"
        ][outcome]

        numerators[fault] = (
            current_priors[fault] * likelihood
        )

    denominator = sum(numerators.values())

    if denominator <= 0:
        raise AssertionError(
            "Invalid Bayesian evidence probability."
        )

    posterior = {
        fault: numerators[fault] / denominator
        for fault in FAULTS
    }

    if not close(sum(posterior.values()), 1.0):
        raise AssertionError(
            "Independent posterior is not normalized."
        )

    return posterior


# =========================================================
# INDEPENDENT TRAJECTORY RECONSTRUCTION
# =========================================================

def validate_trajectory_row(
    row,
    sources,
):

    udi = int(row["UDI"])

    record = sources["rca_test"].loc[udi]

    actual_fault = sources["y_true"][udi]

    if row["actual_fault"] != actual_fault:
        raise AssertionError(
            f"Actual fault mismatch for UDI {udi}"
        )

    completed = (
        []
        if pd.isna(row["completed_tests"])
        or row["completed_tests"] == ""
        else row["completed_tests"].split(",")
    )

    initial_priors = sources["priors"].copy()
    posterior = initial_priors.copy()

    initial_entropy = entropy(
        [posterior[fault] for fault in FAULTS]
    )

    budget = int(row["resource_budget"])
    remaining = budget
    consumed = 0

    for test_id in completed:

        if test_id not in TEST_IDS:
            raise AssertionError(
                f"Unknown test {test_id}"
            )

        outcome = derive_observation(
            record,
            test_id,
            sources["definitions"],
        )

        posterior = update_posterior(
            posterior,
            test_id,
            outcome,
            sources["probability_data"],
        )

        cost = sources["costs"][test_id]

        consumed += cost
        remaining -= cost

    if remaining < 0:
        raise AssertionError(
            f"Budget exceeded for UDI {udi}"
        )

    if int(row["resource_consumed"]) != consumed:
        raise AssertionError(
            f"Resource consumption mismatch for UDI {udi}"
        )

    if int(row["remaining_budget"]) != remaining:
        raise AssertionError(
            f"Remaining budget mismatch for UDI {udi}"
        )

    if not close(
        row["budget_utilization"],
        consumed / budget,
    ):
        raise AssertionError(
            f"Budget utilization mismatch for UDI {udi}"
        )

    if int(row["completed_test_count"]) != len(completed):
        raise AssertionError(
            f"Completed test count mismatch for UDI {udi}"
        )

    if int(row["available_test_count"]) < len(completed):
        raise AssertionError(
            f"More completed tests than available for UDI {udi}"
        )

    ranked = sorted(
        FAULTS,
        key=lambda fault: (
            -posterior[fault],
            fault,
        ),
    )

    predicted = ranked[0]

    if row["predicted_fault"] != predicted:
        raise AssertionError(
            f"Prediction mismatch for UDI {udi}"
        )

    if int(row["top1_correct"]) != int(
        predicted == actual_fault
    ):
        raise AssertionError(
            f"Top-1 correctness mismatch for UDI {udi}"
        )

    if int(row["top3_correct"]) != int(
        actual_fault in ranked[:3]
    ):
        raise AssertionError(
            f"Top-3 correctness mismatch for UDI {udi}"
        )

    final_entropy = entropy(
        [posterior[fault] for fault in FAULTS]
    )

    if not close(
        row["posterior_entropy_bits"],
        final_entropy,
    ):
        raise AssertionError(
            f"Posterior entropy mismatch for UDI {udi}"
        )

    if not close(
        row["entropy_reduction_bits"],
        initial_entropy - final_entropy,
    ):
        raise AssertionError(
            f"Entropy reduction mismatch for UDI {udi}"
        )

    if not close(
        row["initial_entropy_bits"],
        initial_entropy,
    ):
        raise AssertionError(
            f"Initial entropy mismatch for UDI {udi}"
        )

    for fault in FAULTS:

        column = f"posterior_{fault}"

        if not close(
            row[column],
            posterior[fault],
        ):
            raise AssertionError(
                f"Posterior mismatch for {fault}, UDI {udi}"
            )


def validate_all_trajectories(
    results_df,
    sources,
):

    print("\n[3] INDEPENDENT BAYESIAN AND RESOURCE VALIDATION")

    check(
        len(results_df) == 624000,
        "Exactly 624,000 strategy-budget trajectories exist",
    )

    duplicate_columns = [
        "missingness_rate",
        "UDI",
        "repetition",
        "strategy",
        "resource_budget",
    ]

    check(
        not results_df.duplicated(
            subset=duplicate_columns
        ).any(),
        "No duplicate strategy-budget trajectories exist",
    )

    check(
        results_df["resource_consumed"].le(
            results_df["resource_budget"]
        ).all(),
        "No trajectory exceeds its resource budget",
    )

    check(
        (
            results_df["remaining_budget"]
            + results_df["resource_consumed"]
            == results_df["resource_budget"]
        ).all(),
        "Resource accounting is internally consistent",
    )

    check(
        results_df["completed_test_count"].between(
            0, 5
        ).all(),
        "Completed test counts are valid",
    )

    check(
        results_df["predicted_fault"].isin(FAULTS).all(),
        "All final predictions belong to the five fault classes",
    )

    # Full independent posterior and metric reconstruction.
    for index, (_, row) in enumerate(
        results_df.iterrows(),
        start=1,
    ):

        validate_trajectory_row(
            row,
            sources,
        )

        if index % 100000 == 0:
            print(
                f"Independently validated "
                f"{index:,}/624,000 trajectories."
            )

    check(
        True,
        "All 624,000 posterior distributions and predictions independently reproduced",
    )


# =========================================================
# REBUILD AGGREGATE METRICS
# =========================================================

def rebuild_summary(results_df):

    rows = []

    grouped = results_df.groupby(
        [
            "missingness_rate",
            "resource_budget",
            "strategy",
        ],
        sort=True,
    )

    for (
        missingness_rate,
        budget,
        strategy,
    ), group in grouped:

        macro_f1 = f1_score(
            group["actual_fault"],
            group["predicted_fault"],
            labels=FAULTS,
            average="macro",
            zero_division=0,
        )

        rows.append({
            "missingness_rate": float(missingness_rate),
            "resource_budget": int(budget),
            "strategy": strategy,
            "record_evaluations": int(len(group)),
            "top1_accuracy": float(
                group["top1_correct"].mean()
            ),
            "top3_accuracy": float(
                group["top3_correct"].mean()
            ),
            "macro_f1": float(macro_f1),
            "mean_posterior_entropy_bits": float(
                group["posterior_entropy_bits"].mean()
            ),
            "mean_entropy_reduction_bits": float(
                group["entropy_reduction_bits"].mean()
            ),
            "mean_resource_consumed": float(
                group["resource_consumed"].mean()
            ),
            "mean_budget_utilization": float(
                group["budget_utilization"].mean()
            ),
            "mean_tests_completed": float(
                group["completed_test_count"].mean()
            ),
            "mean_available_tests": float(
                group["available_test_count"].mean()
            ),
            "no_test_trajectory_rate": float(
                (
                    group["completed_test_count"] == 0
                ).mean()
            ),
        })

    return pd.DataFrame(rows)


def rebuild_per_class(results_df):

    rows = []

    grouped = results_df.groupby(
        [
            "missingness_rate",
            "resource_budget",
            "strategy",
        ],
        sort=True,
    )

    for (
        missingness_rate,
        budget,
        strategy,
    ), group in grouped:

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                group["actual_fault"],
                group["predicted_fault"],
                labels=FAULTS,
                zero_division=0,
            )
        )

        for index, fault in enumerate(FAULTS):

            rows.append({
                "missingness_rate": float(missingness_rate),
                "resource_budget": int(budget),
                "strategy": strategy,
                "fault": fault,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            })

    return pd.DataFrame(rows)


# =========================================================
# COMPARE SAVED METRICS WITH INDEPENDENT RECOMPUTATION
# =========================================================

def compare_metric_tables(
    expected,
    actual,
    keys,
    numeric_columns,
    description,
):

    merged = expected.merge(
        actual,
        on=keys,
        how="outer",
        suffixes=("_expected", "_actual"),
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise AssertionError(
            f"{description}: group keys do not match."
        )

    for column in numeric_columns:

        expected_values = merged[
            f"{column}_expected"
        ].astype(float)

        actual_values = merged[
            f"{column}_actual"
        ].astype(float)

        differences = (
            expected_values - actual_values
        ).abs()

        if not differences.le(TOLERANCE).all():
            maximum = differences.max()

            raise AssertionError(
                f"{description}: {column} mismatch; "
                f"maximum difference={maximum}"
            )


def validate_aggregate_metrics(results_df):

    print("\n[4] AGGREGATE METRIC RECONSTRUCTION")

    saved_summary = pd.read_csv(SUMMARY_PATH)

    independent_summary = rebuild_summary(
        results_df
    )

    summary_keys = [
        "missingness_rate",
        "resource_budget",
        "strategy",
    ]

    summary_numeric = [
        "record_evaluations",
        "top1_accuracy",
        "top3_accuracy",
        "macro_f1",
        "mean_posterior_entropy_bits",
        "mean_entropy_reduction_bits",
        "mean_resource_consumed",
        "mean_budget_utilization",
        "mean_tests_completed",
        "mean_available_tests",
        "no_test_trajectory_rate",
    ]

    check(
        len(saved_summary) == 96,
        "Saved aggregate summary contains exactly 96 groups",
    )

    compare_metric_tables(
        independent_summary,
        saved_summary,
        summary_keys,
        summary_numeric,
        "Aggregate summary",
    )

    check(
        True,
        "All 96 aggregate metric groups independently reproduced",
    )

    saved_per_class = pd.read_csv(PER_CLASS_PATH)

    independent_per_class = rebuild_per_class(
        results_df
    )

    per_class_keys = [
        "missingness_rate",
        "resource_budget",
        "strategy",
        "fault",
    ]

    per_class_numeric = [
        "precision",
        "recall",
        "f1",
        "support",
    ]

    check(
        len(saved_per_class) == 480,
        "Saved per-class file contains exactly 480 rows",
    )

    compare_metric_tables(
        independent_per_class,
        saved_per_class,
        per_class_keys,
        per_class_numeric,
        "Per-class summary",
    )

    check(
        True,
        "All 480 per-class metric rows independently reproduced",
    )


# =========================================================
# MAIN VALIDATION
# =========================================================

def main():

    print("=" * 76)
    print("SPRINT 4.3: INDEPENDENT MCAR VALIDATION")
    print("=" * 76)

    sources = load_sources()

    print("\n[2] Loading experiment outputs...")

    results_df = pd.read_csv(RESULTS_PATH)

    check(
        len(results_df) == 624000,
        "Record results CSV contains 624,000 rows",
    )

    check(
        len(pd.read_csv(SUMMARY_PATH)) == 96,
        "Aggregate summary CSV contains 96 rows",
    )

    check(
        len(pd.read_csv(PER_CLASS_PATH)) == 480,
        "Per-class CSV contains 480 rows",
    )

    validate_masks(results_df)

    validate_all_trajectories(
        results_df,
        sources,
    )

    validate_aggregate_metrics(
        results_df,
    )

    print("\n" + "=" * 76)
    print("SPRINT 4.3 INDEPENDENT VALIDATION PASSED")
    print("=" * 76)

    print("Dataset SHA256: VERIFIED")
    print("Missingness realizations: 39,000")
    print("Strategy-budget trajectories: 624,000")
    print("Aggregate groups: 96")
    print("Per-class metric rows: 480")
    print("Bayesian posterior reconstruction: PASSED")
    print("MCAR mask reconstruction: PASSED")
    print("Resource accounting: PASSED")
    print("Aggregate metrics: PASSED")
    print("Per-class metrics: PASSED")


if __name__ == "__main__":
    main()


import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PATHS AND CONSTANTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"

MANIFEST_PATH = (
    PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
)

DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

CONFIG_PATH = (
    PROJECT_ROOT / "reports/sprint4/sensor_corruption_model.json"
)

TEST_IDS = ["T1", "T2", "T3", "T4", "T5"]

FEATURES = {
    "T1": "Air temperature [K]",
    "T2": "Process temperature [K]",
    "T3": "Rotational speed [rpm]",
    "T4": "Torque [Nm]",
    "T5": "Tool wear [min]",
}

GAUSSIAN_LEVELS = [0.0, 0.10, 0.25, 0.50, 1.0]

REPLACEMENT_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]

BUDGETS = [2, 3, 5, 7]

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

RANDOM_SEED = 20261223

EXPECTED_DATASET_HASH = (
    "4dc799b6883b14b6950d186bf4ed17b56b42adb1bace0113d54bdcd51e5fea3f"
)

EXPECTED_TRAINING_COUNT = 7714
EXPECTED_EVALUATION_COUNT = 65
EXPECTED_REPETITIONS = 100

TOLERANCE = 1e-10


# =========================================================
# VALIDATION UTILITIES
# =========================================================

CHECKS_PASSED = 0
CHECKS_FAILED = 0


def check(condition, description):

    global CHECKS_PASSED
    global CHECKS_FAILED

    if condition:
        CHECKS_PASSED += 1
        print(f"PASS: {description}")

    else:
        CHECKS_FAILED += 1
        print(f"FAIL: {description}")


def read_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def approximately_equal(actual, expected):

    return math.isclose(
        float(actual),
        float(expected),
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE,
    )


# =========================================================
# LOAD SOURCE ARTIFACTS
# =========================================================

def load_sources():

    print("\n[1] LOADING SOURCE ARTIFACTS")

    required_paths = [
        DATA_PATH,
        MANIFEST_PATH,
        DEFINITIONS_PATH,
        COST_MODEL_PATH,
        CONFIG_PATH,
    ]

    for path in required_paths:
        check(path.is_file(), f"Source file exists: {path.name}")

    if not all(path.is_file() for path in required_paths):
        raise FileNotFoundError(
            "One or more required source files are missing."
        )

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)
    definitions = read_json(DEFINITIONS_PATH)
    cost_model = read_json(COST_MODEL_PATH)
    configuration = read_json(CONFIG_PATH)

    actual_hash = calculate_sha256(DATA_PATH)

    check(
        actual_hash == EXPECTED_DATASET_HASH,
        "Dataset SHA256 matches frozen research dataset.",
    )

    check(
        actual_hash == manifest["dataset_sha256"],
        "Dataset hash matches baseline manifest.",
    )

    check(
        actual_hash == definitions["dataset_sha256"],
        "Dataset hash matches Sprint 2 diagnostic definitions.",
    )

    check(
        actual_hash == cost_model["dataset_sha256"],
        "Dataset hash matches Sprint 4 resource cost model.",
    )

    check(
        actual_hash == configuration["dataset_sha256"],
        "Dataset hash matches Sprint 4.4 configuration.",
    )

    return (
        df,
        manifest,
        definitions,
        cost_model,
        configuration,
        actual_hash,
    )


# =========================================================
# TRAINING COHORT VALIDATION
# =========================================================

def validate_training_cohort(df, manifest):

    print("\n[2] TRAINING COHORT VALIDATION")

    normal_udi = manifest["cohorts_udi"]["normal_train"]

    check(
        len(normal_udi) == EXPECTED_TRAINING_COUNT,
        "Manifest contains exactly 7714 normal_train UDIs.",
    )

    check(
        len(set(normal_udi)) == EXPECTED_TRAINING_COUNT,
        "normal_train UDI identifiers are unique.",
    )

    check(
        not df["UDI"].duplicated().any(),
        "Source dataset contains unique UDI identifiers.",
    )

    normal_train = df[
        df["UDI"].isin(normal_udi)
    ].copy()

    check(
        len(normal_train) == EXPECTED_TRAINING_COUNT,
        "Recovered normal_train contains exactly 7714 records.",
    )

    check(
        set(normal_train["UDI"]) == set(normal_udi),
        "Recovered training UDI set exactly matches manifest.",
    )

    return normal_train


# =========================================================
# SENSOR STATISTICS VALIDATION
# =========================================================

def validate_sensor_statistics(
    normal_train,
    configuration,
):

    print("\n[3] SENSOR STATISTICS VALIDATION")

    sensors = configuration["sensor_definitions"]

    check(
        set(sensors) == set(TEST_IDS),
        "Configuration contains exactly T1 through T5.",
    )

    for test_id in TEST_IDS:

        feature = FEATURES[test_id]

        values = normal_train[feature].astype(float)

        sensor = sensors[test_id]

        finite = np.isfinite(values.to_numpy()).all()

        check(
            finite,
            f"{test_id}: training values are finite.",
        )

        if not finite:
            continue

        actual_mean = float(values.mean())
        actual_std = float(values.std(ddof=1))
        actual_min = float(values.min())
        actual_max = float(values.max())

        check(
            sensor["feature"] == feature,
            f"{test_id}: feature name matches source dataset.",
        )

        check(
            sensor["sample_count"] == EXPECTED_TRAINING_COUNT,
            f"{test_id}: sample count is 7714.",
        )

        check(
            approximately_equal(sensor["mean"], actual_mean),
            f"{test_id}: mean independently reproduced.",
        )

        check(
            approximately_equal(
                sensor["standard_deviation_ddof_1"],
                actual_std,
            ),
            f"{test_id}: sample standard deviation independently reproduced.",
        )

        check(
            approximately_equal(sensor["minimum"], actual_min),
            f"{test_id}: minimum independently reproduced.",
        )

        check(
            approximately_equal(sensor["maximum"], actual_max),
            f"{test_id}: maximum independently reproduced.",
        )

        check(
            sensor["negative_values_clipped_to_zero"] is True,
            f"{test_id}: non-negative clipping is declared.",
        )


# =========================================================
# DIAGNOSTIC BOUNDARY AND COST VALIDATION
# =========================================================

def validate_boundaries_and_costs(
    configuration,
    definitions,
    cost_model,
):

    print("\n[4] DIAGNOSTIC BOUNDARY AND COST VALIDATION")

    sensors = configuration["sensor_definitions"]

    diagnostic_tests = definitions["diagnostic_tests"]

    resource_tests = cost_model["cost_model"]["test_costs"]

    for test_id in TEST_IDS:

        sensor = sensors[test_id]

        diagnostic = diagnostic_tests[test_id]

        resource = resource_tests[test_id]

        check(
            approximately_equal(
                sensor["lower_boundary"],
                diagnostic["lower_boundary"],
            ),
            f"{test_id}: lower boundary matches Sprint 2.",
        )

        check(
            approximately_equal(
                sensor["upper_boundary"],
                diagnostic["upper_boundary"],
            ),
            f"{test_id}: upper boundary matches Sprint 2.",
        )

        check(
            approximately_equal(
                sensor["lower_boundary"],
                resource["lower_boundary"],
            ),
            f"{test_id}: lower boundary matches Sprint 4.1.",
        )

        check(
            approximately_equal(
                sensor["upper_boundary"],
                resource["upper_boundary"],
            ),
            f"{test_id}: upper boundary matches Sprint 4.1.",
        )

        check(
            sensor["resource_cost_units"]
            == resource["cost_units"],
            f"{test_id}: resource cost matches Sprint 4.1.",
        )


# =========================================================
# EXPERIMENT CONFIGURATION VALIDATION
# =========================================================

def validate_experiment_configuration(configuration):

    print("\n[5] EXPERIMENT CONFIGURATION VALIDATION")

    check(
        configuration["training_reference"]["cohort"]
        == "normal_train",
        "Statistics reference the normal_train cohort.",
    )

    check(
        configuration["training_reference"]["record_count"]
        == EXPECTED_TRAINING_COUNT,
        "Training reference count is correct.",
    )

    check(
        configuration["training_reference"][
            "held_out_data_used_for_statistics"
        ] is False,
        "Held-out records were not used for sensor statistics.",
    )

    check(
        configuration["training_reference"][
            "sample_standard_deviation_ddof"
        ] == 1,
        "Sample standard deviation uses ddof=1.",
    )

    check(
        configuration["evaluation"]["evaluation_cohort"]
        == "rca_test",
        "Evaluation cohort is rca_test.",
    )

    check(
        configuration["evaluation"]["expected_records"]
        == EXPECTED_EVALUATION_COUNT,
        "Evaluation cohort contains 65 expected records.",
    )

    check(
        configuration["evaluation"]["resource_budgets"]
        == BUDGETS,
        "All four resource budgets match approved protocol.",
    )

    check(
        configuration["evaluation"]["strategies"]
        == STRATEGIES,
        "All four approved strategies are present in order.",
    )

    gaussian = configuration["experiment_A_gaussian_noise"]

    replacement = configuration["experiment_B_random_replacement"]

    check(
        gaussian["noise_levels"] == GAUSSIAN_LEVELS,
        "Gaussian noise levels match approved protocol.",
    )

    check(
        replacement["corruption_probabilities"]
        == REPLACEMENT_LEVELS,
        "Replacement corruption levels match approved protocol.",
    )

    check(
        gaussian["repetitions_per_record_per_level"]
        == EXPECTED_REPETITIONS,
        "Gaussian experiment uses 100 repetitions.",
    )

    check(
        replacement["repetitions_per_record_per_level"]
        == EXPECTED_REPETITIONS,
        "Replacement experiment uses 100 repetitions.",
    )

    check(
        gaussian["independent_sensor_noise"] is True,
        "Gaussian noise is independently generated per sensor.",
    )

    check(
        replacement["independent_sensor_corruption"] is True,
        "Replacement decisions are independent per sensor.",
    )

    check(
        gaussian["noise_seed_base"] == RANDOM_SEED,
        "Gaussian seed base matches approved seed.",
    )

    check(
        replacement["corruption_seed_base"]
        == RANDOM_SEED + 100000000,
        "Replacement seed stream is separated from Gaussian stream.",
    )

    check(
        gaussian["noise_seed_base"]
        != replacement["corruption_seed_base"],
        "The two experiment seed bases are distinct.",
    )

    check(
        configuration["reproducibility"][
            "same_measurements_across_strategies"
        ] is True,
        "Measurements are shared across strategies.",
    )

    check(
        configuration["reproducibility"][
            "same_measurements_across_budgets"
        ] is True,
        "Measurements are shared across budgets.",
    )

    check(
        configuration["reproducibility"][
            "random_selection_stream_independent"
        ] is True,
        "Random selection uses an independent random stream.",
    )

    controls = configuration["experimental_controls"]

    required_false_controls = [
        "training_priors_refitted",
        "likelihoods_refitted",
        "thresholds_refitted",
        "held_out_data_used_for_noise_statistics",
        "held_out_data_used_for_replacement_sampling",
        "ground_truth_used_for_corruption",
        "ground_truth_used_for_test_selection",
        "ground_truth_used_for_bayesian_updates",
        "resource_costs_changed",
        "production_application_modified",
    ]

    for control in required_false_controls:

        check(
            controls[control] is False,
            f"Experimental control: {control} is False.",
        )

    check(
        controls["research_only"] is True,
        "Experiment is explicitly research-only.",
    )


# =========================================================
# EXPERIMENT DIMENSION VALIDATION
# =========================================================

def validate_experiment_dimensions(configuration):

    print("\n[6] EXPERIMENT DIMENSION VALIDATION")

    gaussian = configuration["experiment_A_gaussian_noise"]

    replacement = configuration["experiment_B_random_replacement"]

    expected_realizations = (
        EXPECTED_EVALUATION_COUNT
        * EXPECTED_REPETITIONS
        * 5
    )

    expected_trajectories = (
        expected_realizations
        * len(STRATEGIES)
        * len(BUDGETS)
    )

    check(
        expected_realizations == 32500,
        "Expected measurement realizations independently calculated.",
    )

    check(
        expected_trajectories == 520000,
        "Expected trajectories independently calculated.",
    )

    for name, experiment in [
        ("Gaussian", gaussian),
        ("Replacement", replacement),
    ]:

        check(
            experiment["expected_measurement_realizations"]
            == expected_realizations,
            f"{name}: measurement realization count is correct.",
        )

        check(
            experiment["expected_strategy_budget_trajectories"]
            == expected_trajectories,
            f"{name}: trajectory count is correct.",
        )

    check(
        expected_trajectories * 2 == 1040000,
        "Combined experiment trajectory count is 1,040,000.",
    )


# =========================================================
# METADATA VALIDATION
# =========================================================

def validate_metadata(configuration):

    print("\n[7] METADATA VALIDATION")

    check(
        configuration["version"] == "1.0",
        "Configuration version is 1.0.",
    )

    check(
        "Sprint 4.4" in configuration["experiment"],
        "Experiment metadata identifies Sprint 4.4.",
    )

    try:

        timestamp = datetime.fromisoformat(
            configuration["created_at_utc"]
        )

        valid_timestamp = (
            timestamp.tzinfo is not None
        )

    except (ValueError, TypeError):

        valid_timestamp = False

    check(
        valid_timestamp,
        "Configuration creation timestamp is valid and timezone-aware.",
    )

    limitations = configuration["methodological_limitations"]

    check(
        len(limitations) >= 8,
        "Methodological limitations are documented.",
    )


# =========================================================
# MAIN
# =========================================================

def main():

    global CHECKS_PASSED
    global CHECKS_FAILED

    print("=" * 76)
    print("SPRINT 4.4 - INDEPENDENT CONFIGURATION VALIDATION")
    print("=" * 76)

    (
        df,
        manifest,
        definitions,
        cost_model,
        configuration,
        dataset_hash,
    ) = load_sources()

    normal_train = validate_training_cohort(
        df,
        manifest,
    )

    validate_sensor_statistics(
        normal_train,
        configuration,
    )

    validate_boundaries_and_costs(
        configuration,
        definitions,
        cost_model,
    )

    validate_experiment_configuration(
        configuration,
    )

    validate_experiment_dimensions(
        configuration,
    )

    validate_metadata(
        configuration,
    )

    print("\n" + "=" * 76)
    print("INDEPENDENT VALIDATION SUMMARY")
    print("=" * 76)

    print("Dataset SHA256:", dataset_hash)
    print("Training records:", len(normal_train))
    print("Sensor definitions:", len(TEST_IDS))
    print("Checks passed:", CHECKS_PASSED)
    print("Checks failed:", CHECKS_FAILED)

    if CHECKS_FAILED:

        print("\nVALIDATION FAILED")

        raise SystemExit(1)

    print("\nALL VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()

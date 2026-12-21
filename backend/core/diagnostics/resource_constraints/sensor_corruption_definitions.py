
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATH = (
    PROJECT_ROOT / "data/processed/ai4i_processed.csv"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
)

DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

OUTPUT_PATH = (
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

GAUSSIAN_NOISE_LEVELS = [
    0.0,
    0.10,
    0.25,
    0.50,
    1.00,
]

REPLACEMENT_CORRUPTION_LEVELS = [
    0.0,
    0.05,
    0.10,
    0.20,
    0.30,
]

REPETITIONS_PER_RECORD = 100

RESOURCE_BUDGETS = [2, 3, 5, 7]

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

RANDOM_SEED = 20261223


# =========================================================
# UTILITIES
# =========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


def read_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


# =========================================================
# LOAD FROZEN TRAINING COHORT
# =========================================================

def load_normal_training_data():

    print("[1/5] Loading frozen dataset and manifest...")

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)
    definitions = read_json(DEFINITIONS_PATH)
    cost_model = read_json(COST_MODEL_PATH)

    dataset_hash = calculate_sha256(DATA_PATH)

    if dataset_hash != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset hash differs from baseline manifest."
        )

    if definitions["dataset_sha256"] != dataset_hash:
        raise ValueError(
            "Diagnostic definitions use another dataset."
        )

    if cost_model["dataset_sha256"] != dataset_hash:
        raise ValueError(
            "Resource cost model uses another dataset."
        )

    normal_udi = manifest["cohorts_udi"]["normal_train"]

    if len(normal_udi) != 7714:
        raise ValueError(
            "Expected exactly 7714 normal_train records."
        )

    if len(set(normal_udi)) != len(normal_udi):
        raise ValueError(
            "Duplicate normal_train UDI identifiers."
        )

    if df["UDI"].duplicated().any():
        raise ValueError(
            "Duplicate UDI identifiers in source dataset."
        )

    normal_train = (
        df[df["UDI"].isin(normal_udi)]
        .copy()
    )

    if len(normal_train) != len(normal_udi):
        raise ValueError(
            "Could not recover all normal_train records."
        )

    if set(normal_train["UDI"]) != set(normal_udi):
        raise ValueError(
            "Recovered normal_train cohort does not match manifest."
        )

    if not set(FEATURES.values()).issubset(df.columns):
        raise ValueError(
            "One or more required sensor features are missing."
        )

    print("Dataset SHA256: VERIFIED")
    print("Normal training records:", len(normal_train))

    return (
        df,
        normal_train,
        manifest,
        definitions,
        cost_model,
        dataset_hash,
    )


# =========================================================
# TRAINING-ONLY SENSOR STATISTICS
# =========================================================

def calculate_sensor_statistics(normal_train):

    print("\n[2/5] Calculating training-only sensor statistics...")

    statistics = {}

    for test_id in TEST_IDS:

        feature = FEATURES[test_id]

        values = normal_train[feature].astype(float)

        if values.isna().any():
            raise ValueError(
                f"Missing training values for {feature}."
            )

        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(
                f"Non-finite training values for {feature}."
            )

        standard_deviation = float(
            values.std(ddof=1)
        )

        if standard_deviation <= 0:
            raise ValueError(
                f"Invalid standard deviation for {feature}."
            )

        statistics[test_id] = {
            "feature": feature,
            "sample_count": int(len(values)),
            "mean": float(values.mean()),
            "standard_deviation_ddof_1": standard_deviation,
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "sampling_method": (
                "Empirical sampling with replacement "
                "from normal_train observations."
            ),
        }

        print(
            f"{test_id}: "
            f"mean={statistics[test_id]['mean']:.8f}, "
            f"std={standard_deviation:.8f}"
        )

    return statistics


# =========================================================
# BUILD EXPERIMENT CONFIGURATION
# =========================================================

def build_experiment_configuration(
    statistics,
    definitions,
    cost_model,
    dataset_hash,
):

    print("\n[3/5] Building frozen experiment configuration...")

    diagnostic_tests = definitions["diagnostic_tests"]

    if set(diagnostic_tests) != set(TEST_IDS):
        raise ValueError(
            "Expected exactly five diagnostic definitions."
        )

    resource_tests = cost_model["cost_model"]["test_costs"]

    if set(resource_tests) != set(TEST_IDS):
        raise ValueError(
            "Expected exactly five resource cost definitions."
        )

    sensor_definitions = {}

    for test_id in TEST_IDS:

        definition = diagnostic_tests[test_id]
        resource = resource_tests[test_id]

        feature = FEATURES[test_id]

        if definition["feature"] != feature:
            raise ValueError(
                f"Feature mismatch for {test_id}."
            )

        if resource["feature"] != feature:
            raise ValueError(
                f"Resource feature mismatch for {test_id}."
            )

        if (
            float(definition["lower_boundary"])
            != float(resource["lower_boundary"])
        ):
            raise ValueError(
                f"Lower boundary mismatch for {test_id}."
            )

        if (
            float(definition["upper_boundary"])
            != float(resource["upper_boundary"])
        ):
            raise ValueError(
                f"Upper boundary mismatch for {test_id}."
            )

        sensor_definitions[test_id] = {
            **statistics[test_id],
            "lower_boundary": float(
                definition["lower_boundary"]
            ),
            "upper_boundary": float(
                definition["upper_boundary"]
            ),
            "resource_cost_units": int(
                resource["cost_units"]
            ),
            "negative_values_clipped_to_zero": True,
        }

    expected_realizations_per_experiment = (
        65
        * REPETITIONS_PER_RECORD
        * len(GAUSSIAN_NOISE_LEVELS)
    )

    expected_trajectories_per_experiment = (
        expected_realizations_per_experiment
        * len(STRATEGIES)
        * len(RESOURCE_BUDGETS)
    )

    configuration = {

        "experiment": (
            "Sprint 4.4 - Noisy and Unreliable Telemetry"
        ),

        "version": "1.0",

        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "dataset_sha256": dataset_hash,

        "research_question": (
            "How do measurement noise and intermittent "
            "sensor-value corruption affect resource-constrained "
            "adaptive fault diagnosis?"
        ),

        "training_reference": {
            "cohort": "normal_train",
            "record_count": 7714,
            "held_out_data_used_for_statistics": False,
            "sample_standard_deviation_ddof": 1,
            "empirical_sampling_source": "normal_train",
        },

        "sensor_definitions": sensor_definitions,

        "experiment_A_gaussian_noise": {

            "experiment_name": "Gaussian measurement noise",

            "noise_levels": GAUSSIAN_NOISE_LEVELS,

            "formula": (
                "X_observed = max(0, "
                "X_original + Z * sigma * lambda)"
            ),

            "distribution": "Standard normal",

            "noise_scale": (
                "Sensor-specific sample standard deviation "
                "calculated from normal_train."
            ),

            "independent_sensor_noise": True,

            "noise_seed_base": RANDOM_SEED,

            "negative_measurements_clipped": True,

            "repetitions_per_record_per_level": (
                REPETITIONS_PER_RECORD
            ),

            "expected_measurement_realizations": (
                expected_realizations_per_experiment
            ),

            "expected_strategy_budget_trajectories": (
                expected_trajectories_per_experiment
            ),
        },

        "experiment_B_random_replacement": {

            "experiment_name": (
                "Intermittent random replacement contamination"
            ),

            "corruption_probabilities": (
                REPLACEMENT_CORRUPTION_LEVELS
            ),

            "formula": (
                "With probability p, replace the original "
                "measurement with an independent sample "
                "from the corresponding normal_train "
                "empirical distribution."
            ),

            "sampling_method": (
                "Uniform random sampling with replacement "
                "from observed normal_train sensor values."
            ),

            "independent_sensor_corruption": True,

            "corruption_seed_base": (
                RANDOM_SEED + 100000000
            ),

            "repetitions_per_record_per_level": (
                REPETITIONS_PER_RECORD
            ),

            "expected_measurement_realizations": (
                expected_realizations_per_experiment
            ),

            "expected_strategy_budget_trajectories": (
                expected_trajectories_per_experiment
            ),
        },

        "evaluation": {

            "evaluation_cohort": "rca_test",

            "expected_records": 65,

            "resource_budgets": RESOURCE_BUDGETS,

            "strategies": STRATEGIES,

            "primary_metrics": [
                "top1_accuracy",
                "top3_accuracy",
                "macro_f1",
                "posterior_entropy_bits",
                "entropy_reduction_bits",
                "mean_resource_consumed",
                "budget_utilization",
                "tests_selected",
            ],

            "additional_metrics": [
                "per_class_precision_recall_f1",
                "maximum_posterior_probability",
                "mean_measurement_corruption_count",
                "measurement_corruption_rate",
                "negative_value_clipping_count",
            ],
        },

        "reproducibility": {

            "random_seed_base": RANDOM_SEED,

            "noise_and_corruption_streams_independent": True,

            "random_selection_stream_independent": True,

            "same_measurements_across_strategies": True,

            "same_measurements_across_budgets": True,

            "same_held_out_records": True,

            "repetitions_per_record_per_condition": (
                REPETITIONS_PER_RECORD
            ),
        },

        "experimental_controls": {

            "training_priors_refitted": False,

            "likelihoods_refitted": False,

            "thresholds_refitted": False,

            "held_out_data_used_for_noise_statistics": False,

            "held_out_data_used_for_replacement_sampling": False,

            "ground_truth_used_for_corruption": False,

            "ground_truth_used_for_test_selection": False,

            "ground_truth_used_for_bayesian_updates": False,

            "resource_costs_changed": False,

            "production_application_modified": False,

            "research_only": True,
        },

        "methodological_limitations": [

            "Gaussian noise is a synthetic additive measurement-error model.",

            "Random replacement contamination does not represent every sensor fault mechanism.",

            "Replacement values are sampled from the normal_train empirical distribution.",

            "Non-negative clipping introduces a boundary effect for physically non-negative measurements.",

            "Conditional independence of diagnostic outcomes given fault hypotheses may be violated.",

            "The 65-record held-out cohort limits generalization.",

            "Repeated realizations on the same UDI are not independent machines.",

            "Synthetic resource costs do not represent actual industrial costs.",

            "Greedy information-gain selection is not guaranteed to be globally optimal.",
        ],
    }

    return configuration


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 76)
    print("SPRINT 4.4 - SENSOR CORRUPTION DEFINITIONS")
    print("=" * 76)

    (
        df,
        normal_train,
        manifest,
        definitions,
        cost_model,
        dataset_hash,
    ) = load_normal_training_data()

    statistics = calculate_sensor_statistics(
        normal_train
    )

    configuration = build_experiment_configuration(
        statistics,
        definitions,
        cost_model,
        dataset_hash,
    )

    print("\n[4/5] Checking experiment dimensions...")

    expected_realizations = 32500
    expected_trajectories = 520000

    for experiment_key in [
        "experiment_A_gaussian_noise",
        "experiment_B_random_replacement",
    ]:

        experiment = configuration[experiment_key]

        if (
            experiment["expected_measurement_realizations"]
            != expected_realizations
        ):
            raise ValueError(
                "Unexpected measurement realization count."
            )

        if (
            experiment["expected_strategy_budget_trajectories"]
            != expected_trajectories
        ):
            raise ValueError(
                "Unexpected strategy trajectory count."
            )

    if configuration["training_reference"]["record_count"] != 7714:
        raise ValueError(
            "Unexpected training reference size."
        )

    print("Gaussian experiment realizations:", expected_realizations)
    print("Replacement experiment realizations:", expected_realizations)
    print("Trajectories per experiment:", expected_trajectories)

    print("\n[5/5] Saving frozen configuration...")

    write_json(
        OUTPUT_PATH,
        configuration,
    )

    print("\n" + "=" * 76)
    print("SPRINT 4.4 CONFIGURATION GENERATED")
    print("=" * 76)

    print("Dataset SHA256:", dataset_hash)
    print("Training cohort: normal_train")
    print("Training records:", len(normal_train))
    print("Sensor definitions:", len(statistics))
    print("Gaussian levels:", GAUSSIAN_NOISE_LEVELS)
    print("Replacement levels:", REPLACEMENT_CORRUPTION_LEVELS)
    print("Budgets:", RESOURCE_BUDGETS)
    print("Strategies:", len(STRATEGIES))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

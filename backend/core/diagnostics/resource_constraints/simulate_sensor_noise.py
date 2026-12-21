
import gc
import gzip
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
)

from backend.core.diagnostics.resource_constraints.resource_aware_selector import (
    ResourceAwareSelector,
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"

MANIFEST_PATH = (
    PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
)

DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

CONFIG_PATH = (
    PROJECT_ROOT / "reports/sprint4/sensor_corruption_model.json"
)

NOISE_OUTPUT_DIR = (
    PROJECT_ROOT / "reports/sprint4/sensor_noise"
)

REPLACEMENT_OUTPUT_DIR = (
    PROJECT_ROOT / "reports/sprint4/unreliable_telemetry"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

TEST_IDS = ["T1", "T2", "T3", "T4", "T5"]

OUTCOMES = ["LOW", "NORMAL", "HIGH"]

FEATURES = {
    "T1": "Air temperature [K]",
    "T2": "Process temperature [K]",
    "T3": "Rotational speed [rpm]",
    "T4": "Torque [Nm]",
    "T5": "Tool wear [min]",
}

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

RESOURCE_BUDGETS = [2, 3, 5, 7]

GAUSSIAN_LEVELS = [0.0, 0.10, 0.25, 0.50, 1.0]

REPLACEMENT_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]

REPETITIONS_PER_RECORD = 100

RANDOM_SEED = 20261223

TOLERANCE = 1e-9


# =========================================================
# UTILITIES
# =========================================================

def read_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def entropy(probabilities):

    result = 0.0

    for probability in probabilities.values():

        if probability > 0:
            result -= probability * math.log2(probability)

    return result


def validate_distribution(probabilities, name):

    if set(probabilities) != set(FAULTS):
        raise ValueError(
            f"{name} must contain exactly five fault classes."
        )

    values = list(probabilities.values())

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError(
            f"{name} contains invalid probabilities."
        )

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=TOLERANCE,
    ):
        raise ValueError(
            f"{name} does not sum to one."
        )


# =========================================================
# LOAD AND VERIFY EXPERIMENT DATA
# =========================================================

def load_experiment_data():

    print("[1/7] Loading frozen experiment artifacts...")

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)

    definitions = read_json(DEFINITIONS_PATH)

    probability_data = read_json(PROBABILITY_PATH)

    cost_model = read_json(COST_MODEL_PATH)

    configuration = read_json(CONFIG_PATH)

    dataset_hash = calculate_sha256(DATA_PATH)

    if dataset_hash != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset hash differs from baseline manifest."
        )

    if dataset_hash != definitions["dataset_sha256"]:
        raise ValueError(
            "Dataset hash differs from Sprint 2 definitions."
        )

    if dataset_hash != cost_model["dataset_sha256"]:
        raise ValueError(
            "Dataset hash differs from Sprint 4 cost model."
        )

    if dataset_hash != configuration["dataset_sha256"]:
        raise ValueError(
            "Dataset hash differs from Sprint 4.4 configuration."
        )

    print("Dataset SHA256: VERIFIED")

    # -----------------------------------------------------
    # Recover the exact normal training cohort.
    # -----------------------------------------------------

    normal_udi = manifest["cohorts_udi"]["normal_train"]

    normal_train = df[
        df["UDI"].isin(normal_udi)
    ].copy()

    if len(normal_train) != 7714:
        raise ValueError(
            "Expected exactly 7714 normal_train records."
        )

    if set(normal_train["UDI"]) != set(normal_udi):
        raise ValueError(
            "normal_train UDI mismatch."
        )

    # -----------------------------------------------------
    # Recover the exact held-out RCA cohort.
    # -----------------------------------------------------

    rca_udi = manifest["cohorts_udi"]["rca_test"]

    rca_test = (
        df[df["UDI"].isin(rca_udi)]
        .copy()
        .sort_values("UDI")
        .reset_index(drop=True)
    )

    if len(rca_test) != 65:
        raise ValueError(
            "Expected exactly 65 rca_test records."
        )

    if set(rca_test["UDI"]) != set(rca_udi):
        raise ValueError(
            "rca_test UDI mismatch."
        )

    if set(normal_udi).intersection(set(rca_udi)):
        raise ValueError(
            "Training and evaluation UDI overlap."
        )

    if rca_test["UDI"].duplicated().any():
        raise ValueError(
            "Duplicate UDI in evaluation cohort."
        )

    # -----------------------------------------------------
    # Recover actual fault labels for scoring only.
    # -----------------------------------------------------

    y_true = []

    for _, record in rca_test.iterrows():

        active_faults = [
            fault
            for fault in FAULTS
            if int(record[fault]) == 1
        ]

        if len(active_faults) != 1:
            raise ValueError(
                f"UDI {record['UDI']} does not have exactly "
                "one fault label."
            )

        y_true.append(active_faults[0])

    # -----------------------------------------------------
    # Validate the approved experimental configuration.
    # -----------------------------------------------------

    if configuration["training_reference"]["record_count"] != 7714:
        raise ValueError(
            "Invalid training reference count."
        )

    if configuration["evaluation"]["expected_records"] != 65:
        raise ValueError(
            "Invalid evaluation cohort specification."
        )

    if configuration["evaluation"]["resource_budgets"] != RESOURCE_BUDGETS:
        raise ValueError(
            "Resource budgets differ from approved configuration."
        )

    if configuration["evaluation"]["strategies"] != STRATEGIES:
        raise ValueError(
            "Strategies differ from approved configuration."
        )

    if configuration["experiment_A_gaussian_noise"]["noise_levels"] != GAUSSIAN_LEVELS:
        raise ValueError(
            "Gaussian noise levels differ from approved configuration."
        )

    if configuration["experiment_B_random_replacement"]["corruption_probabilities"] != REPLACEMENT_LEVELS:
        raise ValueError(
            "Replacement levels differ from approved configuration."
        )

    if len(normal_train) != 7714:
        raise ValueError(
            "Training cohort size mismatch."
        )

    # -----------------------------------------------------
    # Validate frozen test definitions and costs.
    # -----------------------------------------------------

    diagnostic_tests = definitions["diagnostic_tests"]

    if set(diagnostic_tests) != set(TEST_IDS):
        raise ValueError(
            "Expected exactly five diagnostic tests."
        )

    resource_tests = cost_model["cost_model"]["test_costs"]

    if set(resource_tests) != set(TEST_IDS):
        raise ValueError(
            "Expected exactly five resource costs."
        )

    for test_id in TEST_IDS:

        feature = FEATURES[test_id]

        definition = diagnostic_tests[test_id]

        sensor = configuration["sensor_definitions"][test_id]

        resource = resource_tests[test_id]

        if definition["feature"] != feature:
            raise ValueError(
                f"Feature mismatch for {test_id}."
            )

        if sensor["feature"] != feature:
            raise ValueError(
                f"Configuration feature mismatch for {test_id}."
            )

        if resource["feature"] != feature:
            raise ValueError(
                f"Resource feature mismatch for {test_id}."
            )

        if (
            float(definition["lower_boundary"])
            != float(sensor["lower_boundary"])
        ):
            raise ValueError(
                f"Threshold mismatch for {test_id}."
            )

        if (
            float(definition["upper_boundary"])
            != float(sensor["upper_boundary"])
        ):
            raise ValueError(
                f"Threshold mismatch for {test_id}."
            )

        if (
            float(resource["lower_boundary"])
            != float(sensor["lower_boundary"])
        ):
            raise ValueError(
                f"Resource lower boundary mismatch for {test_id}."
            )

        if (
            float(resource["upper_boundary"])
            != float(sensor["upper_boundary"])
        ):
            raise ValueError(
                f"Resource upper boundary mismatch for {test_id}."
            )

    # -----------------------------------------------------
    # Validate training-derived probability model.
    # -----------------------------------------------------

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    validate_distribution(
        priors,
        "Initial fault priors",
    )

    if set(probability_data["diagnostic_tests"]) != set(TEST_IDS):
        raise ValueError(
            "Probability model must contain T1-T5."
        )

    for test_id in TEST_IDS:

        for fault in FAULTS:

            likelihoods = probability_data[
                "diagnostic_tests"
            ][test_id]["outcomes"][fault]["probabilities"]

            if set(likelihoods) != set(OUTCOMES):
                raise ValueError(
                    f"Invalid outcomes for {test_id}/{fault}."
                )

            if any(
                not math.isfinite(float(value))
                or float(value) < 0
                for value in likelihoods.values()
            ):
                raise ValueError(
                    f"Invalid likelihood for {test_id}/{fault}."
                )

            if not math.isclose(
                sum(likelihoods.values()),
                1.0,
                abs_tol=TOLERANCE,
            ):
                raise ValueError(
                    f"Likelihood distribution invalid for {test_id}/{fault}."
                )

    print("Training records:", len(normal_train))
    print("Held-out records:", len(rca_test))
    print("Fault classes:", FAULTS)
    print("Five diagnostic tests: VERIFIED")
    print("Training probability model: VERIFIED")
    print("Frozen thresholds and costs: VERIFIED")

    return {
        "df": df,
        "normal_train": normal_train,
        "rca_test": rca_test,
        "y_true": y_true,
        "manifest": manifest,
        "definitions": definitions,
        "probability_data": probability_data,
        "cost_model": cost_model,
        "configuration": configuration,
        "priors": priors,
        "dataset_sha256": dataset_hash,
    }


# =========================================================
# SENSOR OUTCOME GENERATION
# =========================================================

def derive_observation(record, test_id, definitions):

    test = definitions["diagnostic_tests"][test_id]

    value = float(record[FEATURES[test_id]])

    if not math.isfinite(value):
        raise ValueError(
            f"Non-finite observed value for {test_id}."
        )

    lower = float(test["lower_boundary"])
    upper = float(test["upper_boundary"])

    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


# =========================================================
# GAUSSIAN MEASUREMENT NOISE
# =========================================================

def generate_gaussian_measurements(
    record,
    noise_multiplier,
    configuration,
    seed,
):

    rng = np.random.default_rng(seed)

    corrupted_record = record.copy()

    corruption_count = 0
    clipping_count = 0

    for test_id in TEST_IDS:

        feature = FEATURES[test_id]

        sensor = configuration["sensor_definitions"][test_id]

        original = float(record[feature])

        sigma = float(
            sensor["standard_deviation_ddof_1"]
        )

        noise = float(
            rng.normal(
                loc=0.0,
                scale=sigma * noise_multiplier,
            )
        )

        noisy_value = original + noise

        if noisy_value < 0:
            noisy_value = 0.0
            clipping_count += 1

        if noise_multiplier > 0:
            corruption_count += 1

        corrupted_record[feature] = noisy_value

    return {
        "record": corrupted_record,
        "corruption_count": corruption_count,
        "clipping_count": clipping_count,
    }


# =========================================================
# RANDOM REPLACEMENT CONTAMINATION
# =========================================================

def generate_replacement_measurements(
    record,
    corruption_probability,
    normal_train,
    configuration,
    seed,
):

    rng = np.random.default_rng(seed)

    corrupted_record = record.copy()

    corruption_count = 0

    for test_id in TEST_IDS:

        feature = FEATURES[test_id]

        should_replace = (
            rng.random() < corruption_probability
        )

        if not should_replace:
            continue

        empirical_values = normal_train[
            feature
        ].to_numpy(dtype=float)

        sampled_index = int(
            rng.integers(
                low=0,
                high=len(empirical_values),
            )
        )

        replacement_value = float(
            empirical_values[sampled_index]
        )

        if not math.isfinite(replacement_value):
            raise ValueError(
                f"Invalid replacement value for {test_id}."
            )

        corrupted_record[feature] = replacement_value

        corruption_count += 1

    return {
        "record": corrupted_record,
        "corruption_count": corruption_count,
        "clipping_count": 0,
    }


# =========================================================
# BAYESIAN UPDATE
# =========================================================

def update_posterior(
    current_priors,
    test_id,
    observed_outcome,
    probability_data,
):

    if test_id not in TEST_IDS:
        raise ValueError(
            f"Unknown diagnostic test: {test_id}"
        )

    if observed_outcome not in OUTCOMES:
        raise ValueError(
            "Invalid observed outcome."
        )

    test_data = probability_data[
        "diagnostic_tests"
    ][test_id]

    numerators = {}

    for fault in FAULTS:

        likelihood = test_data[
            "outcomes"
        ][fault]["probabilities"][observed_outcome]

        numerators[fault] = (
            current_priors[fault] * likelihood
        )

    evidence_probability = sum(numerators.values())

    if evidence_probability <= 0:
        raise ValueError(
            "Observed outcome has zero evidence probability."
        )

    posterior = {
        fault: numerators[fault] / evidence_probability
        for fault in FAULTS
    }

    validate_distribution(
        posterior,
        "Updated posterior",
    )

    return posterior


# =========================================================
# PREDICTION METRICS
# =========================================================

def calculate_prediction_metrics(
    posterior,
    actual_fault,
    initial_entropy,
):

    ranked_faults = sorted(
        FAULTS,
        key=lambda fault: (
            -posterior[fault],
            fault,
        ),
    )

    current_entropy = entropy(posterior)

    return {
        "predicted_fault": ranked_faults[0],

        "top1_correct": int(
            ranked_faults[0] == actual_fault
        ),

        "top3_correct": int(
            actual_fault in ranked_faults[:3]
        ),

        "posterior_entropy_bits": current_entropy,

        "entropy_reduction_bits": (
            initial_entropy - current_entropy
        ),

        "maximum_posterior_probability": max(
            posterior.values()
        ),
    }


# =========================================================
# ONE RESOURCE-CONSTRAINED DIAGNOSIS
# =========================================================

def run_diagnosis(
    record,
    udi,
    actual_fault,
    strategy,
    budget,
    selector,
    definitions,
    probability_data,
    initial_priors,
    random_seed,
    condition_type,
    condition_level,
    repetition,
    corruption_count,
    clipping_count,
):

    current_priors = initial_priors.copy()

    initial_entropy = entropy(current_priors)

    remaining_budget = budget

    completed_tests = []

    history = []

    rng = random.Random(random_seed)

    termination_reason = None

    while True:

        selection = selector.select_next_test(
            strategy=strategy,
            priors=current_priors,
            completed_tests=completed_tests,
            remaining_budget=remaining_budget,
            rng=rng if strategy == "random_feasible" else None,
        )

        if selection is None:

            affordable = selector.get_affordable_tests(
                completed_tests,
                remaining_budget,
            )

            if not affordable:

                termination_reason = (
                    "budget_exhausted"
                    if any(
                        test_id not in completed_tests
                        for test_id in TEST_IDS
                    )
                    else "all_tests_completed"
                )

            break

        test_id = selection["selected_test"]

        if test_id in completed_tests:
            raise RuntimeError(
                "Selector repeated a completed test."
            )

        # Only the selected sensor is accessed.
        observed_outcome = derive_observation(
            record,
            test_id,
            definitions,
        )

        posterior = update_posterior(
            current_priors,
            test_id,
            observed_outcome,
            probability_data,
        )

        cost = selector.costs[test_id]["cost_units"]

        if cost > remaining_budget:
            raise RuntimeError(
                "Selected test exceeds remaining budget."
            )

        remaining_before = remaining_budget

        remaining_budget -= cost

        completed_tests.append(test_id)

        metrics = calculate_prediction_metrics(
            posterior,
            actual_fault,
            initial_entropy,
        )

        history.append({
            "step": len(completed_tests),
            "test_id": test_id,
            "observed_outcome": observed_outcome,
            "test_cost": cost,
            "remaining_budget_before": remaining_before,
            "remaining_budget_after": remaining_budget,
            **metrics,
        })

        current_priors = posterior

    if termination_reason is None:
        termination_reason = (
            "all_tests_completed"
            if len(completed_tests) == len(TEST_IDS)
            else "no_affordable_tests_remaining"
        )

    final_metrics = calculate_prediction_metrics(
        current_priors,
        actual_fault,
        initial_entropy,
    )

    resource_consumed = budget - remaining_budget

    return {
        "condition_type": condition_type,
        "condition_level": condition_level,
        "UDI": int(udi),
        "repetition": int(repetition),
        "actual_fault": actual_fault,
        "strategy": strategy,
        "resource_budget": int(budget),
        "completed_test_count": len(completed_tests),
        "completed_tests": ",".join(completed_tests),
        "test_sequence": " -> ".join(completed_tests),
        "resource_consumed": resource_consumed,
        "remaining_budget": remaining_budget,
        "budget_utilization": (
            resource_consumed / budget
            if budget > 0 else 0.0
        ),
        "termination_reason": termination_reason,
        "measurement_corruption_count": corruption_count,
        "measurement_corruption_rate": (
            corruption_count / len(TEST_IDS)
        ),
        "negative_value_clipping_count": clipping_count,
        **final_metrics,
        "posterior_TWF": current_priors["TWF"],
        "posterior_HDF": current_priors["HDF"],
        "posterior_PWF": current_priors["PWF"],
        "posterior_OSF": current_priors["OSF"],
        "posterior_RNF": current_priors["RNF"],
    }


# =========================================================
# AGGREGATE PERFORMANCE
# =========================================================

def build_summary(results_df):

    rows = []

    grouped = results_df.groupby(
        [
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
        ],
        sort=True,
    )

    for (
        condition_type,
        condition_level,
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
            "condition_type": condition_type,
            "condition_level": float(condition_level),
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
            "mean_corruption_count": float(
                group["measurement_corruption_count"].mean()
            ),
            "mean_corruption_rate": float(
                group["measurement_corruption_rate"].mean()
            ),
            "mean_clipping_count": float(
                group["negative_value_clipping_count"].mean()
            ),
        })

    return pd.DataFrame(rows)


# =========================================================
# PER-CLASS PERFORMANCE
# =========================================================

def build_per_class_summary(results_df):

    rows = []

    grouped = results_df.groupby(
        [
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
        ],
        sort=True,
    )

    for (
        condition_type,
        condition_level,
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
                "condition_type": condition_type,
                "condition_level": float(condition_level),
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
# DETERMINISTIC RANDOM SEEDS
# =========================================================

def build_realization_seed(
    experiment_index,
    level_index,
    udi,
    repetition,
):

    return (
        RANDOM_SEED
        + experiment_index * 1_000_000_000
        + level_index * 100_000_000
        + int(udi) * 100
        + repetition
    )


def build_selection_seed(
    realization_seed,
    budget,
    strategy_index,
):

    return (
        realization_seed
        + 10_000_000_000
        + budget * 10_000
        + strategy_index * 1_000
    )


# =========================================================
# EXPERIMENT METADATA
# =========================================================

def build_experiment_metadata(
    data,
    experiment_type,
    levels,
    realization_count,
    trajectory_count,
):

    class_distribution = (
        pd.Series(data["y_true"])
        .value_counts()
        .reindex(FAULTS, fill_value=0)
        .to_dict()
    )

    if experiment_type == "gaussian_noise":

        description = (
            "Additive Gaussian measurement noise."
        )

        mechanism = (
            "X_observed = max(0, X_original + "
            "Z * sigma_training * noise_multiplier)."
        )

    else:

        description = (
            "Intermittent random replacement contamination."
        )

        mechanism = (
            "Each sensor measurement is independently "
            "replaced with probability p by a sample drawn "
            "with replacement from its normal_train empirical "
            "distribution."
        )

    return {
        "experiment": "Sprint 4.4 - " + description,
        "version": "1.0",
        "dataset_sha256": data["dataset_sha256"],
        "evaluation_cohort": "rca_test",
        "evaluation_records": 65,
        "fault_class_distribution": {
            fault: int(count)
            for fault, count in class_distribution.items()
        },
        "experiment_type": experiment_type,
        "condition_levels": levels,
        "repetitions_per_record_per_level": (
            REPETITIONS_PER_RECORD
        ),
        "corruption_mechanism": mechanism,
        "training_statistics_cohort": "normal_train",
        "training_statistics_record_count": 7714,
        "measurement_realizations": int(realization_count),
        "strategy_budget_trajectories": int(trajectory_count),
        "resource_budgets": RESOURCE_BUDGETS,
        "strategies": STRATEGIES,
        "resource_costs": {
            test_id: int(
                data["cost_model"]["cost_model"][
                    "test_costs"
                ][test_id]["cost_units"]
            )
            for test_id in TEST_IDS
        },
        "random_seed_base": RANDOM_SEED,
        "same_corrupted_measurements_across_strategies": True,
        "same_corrupted_measurements_across_budgets": True,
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
        "limitations": [
            "Synthetic sensor corruption does not represent every real-world sensor failure mechanism.",
            "Gaussian noise is independently generated across sensors.",
            "Random replacement contamination does not guarantee extreme outliers.",
            "The empirical replacement distribution is derived from normal_train.",
            "Conditional independence of diagnostic outcomes given fault hypotheses may be violated.",
            "The 65-record evaluation cohort limits generalization.",
            "Repeated simulations on the same UDI are not independent machines.",
            "Resource costs are synthetic normalized experimental units.",
            "Greedy information-gain selection is not guaranteed to be globally optimal.",
        ],
    }


# =========================================================
# ONE EXPERIMENT
# =========================================================

def run_experiment(
    data,
    selector,
    experiment_type,
    levels,
    experiment_index,
):

    if experiment_type == "gaussian_noise":

        output_dir = NOISE_OUTPUT_DIR

    else:

        output_dir = REPLACEMENT_OUTPUT_DIR

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rca_test = data["rca_test"]
    y_true = data["y_true"]

    all_results = []

    total_realizations = (
        len(rca_test)
        * REPETITIONS_PER_RECORD
        * len(levels)
    )

    total_trajectories = (
        total_realizations
        * len(STRATEGIES)
        * len(RESOURCE_BUDGETS)
    )

    realization_count = 0

    print("\n" + "=" * 76)
    print("RUNNING:", experiment_type.upper())
    print("=" * 76)

    print("Condition levels:", levels)
    print("Measurement realizations:", total_realizations)
    print("Expected trajectories:", total_trajectories)

    for level_index, condition_level in enumerate(levels):

        print(
            f"\nCondition level: {condition_level}"
        )

        for record_index, record in rca_test.iterrows():

            udi = int(record["UDI"])

            actual_fault = y_true[record_index]

            for repetition in range(REPETITIONS_PER_RECORD):

                realization_seed = build_realization_seed(
                    experiment_index,
                    level_index,
                    udi,
                    repetition,
                )

                # -----------------------------------------
                # Generate the corrupted readings once.
                # -----------------------------------------

                if experiment_type == "gaussian_noise":

                    corruption = generate_gaussian_measurements(
                        record=record,
                        noise_multiplier=condition_level,
                        configuration=data["configuration"],
                        seed=realization_seed,
                    )

                else:

                    replacement_seed = (
                        realization_seed + 5_000_000_000
                    )

                    corruption = generate_replacement_measurements(
                        record=record,
                        corruption_probability=condition_level,
                        normal_train=data["normal_train"],
                        configuration=data["configuration"],
                        seed=replacement_seed,
                    )

                corrupted_record = corruption["record"]

                corruption_count = corruption[
                    "corruption_count"
                ]

                clipping_count = corruption[
                    "clipping_count"
                ]

                realization_count += 1

                # -----------------------------------------
                # Same corrupted record across all methods.
                # -----------------------------------------

                for budget in RESOURCE_BUDGETS:

                    for strategy_index, strategy in enumerate(
                        STRATEGIES
                    ):

                        random_seed = build_selection_seed(
                            realization_seed,
                            budget,
                            strategy_index,
                        )

                        result = run_diagnosis(
                            record=corrupted_record,
                            udi=udi,
                            actual_fault=actual_fault,
                            strategy=strategy,
                            budget=budget,
                            selector=selector,
                            definitions=data["definitions"],
                            probability_data=data["probability_data"],
                            initial_priors=data["priors"],
                            random_seed=random_seed,
                            condition_type=experiment_type,
                            condition_level=condition_level,
                            repetition=repetition,
                            corruption_count=corruption_count,
                            clipping_count=clipping_count,
                        )

                        result["realization_seed"] = realization_seed

                        all_results.append(result)

                if realization_count % 1000 == 0:

                    print(
                        f"Processed {realization_count}/"
                        f"{total_realizations} measurement realizations."
                    )

    # -----------------------------------------------------
    # Validate raw trajectory count.
    # -----------------------------------------------------

    print("\nValidating trajectories...")

    results_df = pd.DataFrame(all_results)

    if len(results_df) != total_trajectories:
        raise ValueError(
            f"Expected {total_trajectories} trajectories, "
            f"received {len(results_df)}."
        )

    duplicate_columns = [
        "condition_level",
        "UDI",
        "repetition",
        "strategy",
        "resource_budget",
    ]

    if results_df.duplicated(
        subset=duplicate_columns
    ).any():
        raise ValueError(
            "Duplicate trajectory detected."
        )

    if not results_df["predicted_fault"].isin(FAULTS).all():
        raise ValueError(
            "Invalid predicted fault."
        )

    if (
        results_df["resource_consumed"]
        > results_df["resource_budget"]
    ).any():
        raise ValueError(
            "Resource budget exceeded."
        )

    if (
        results_df["remaining_budget"]
        + results_df["resource_consumed"]
        != results_df["resource_budget"]
    ).any():
        raise ValueError(
            "Resource accounting failed."
        )

    if not results_df["completed_test_count"].between(0, 5).all():
        raise ValueError(
            "Invalid completed test count."
        )

    if (
        results_df["measurement_corruption_count"]
        .between(0, 5)
        .all()
        is False
    ):
        raise ValueError(
            "Invalid measurement corruption count."
        )

    posterior_columns = [
        "posterior_TWF",
        "posterior_HDF",
        "posterior_PWF",
        "posterior_OSF",
        "posterior_RNF",
    ]

    posterior_values = results_df[posterior_columns]

    if posterior_values.isna().any().any():
        raise ValueError(
            "Missing posterior values."
        )

    if not np.isfinite(posterior_values.to_numpy()).all():
        raise ValueError(
            "Non-finite posterior values."
        )

    if not posterior_values.apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError(
            "Posterior values outside [0,1]."
        )

    if not np.allclose(
        posterior_values.sum(axis=1).to_numpy(),
        1.0,
        atol=TOLERANCE,
    ):
        raise ValueError(
            "Posterior distributions are not normalized."
        )

    # Verify that all strategies and budgets share
    # the same measurement corruption per realization.
    corruption_consistency = results_df.groupby(
        [
            "condition_level",
            "UDI",
            "repetition",
        ]
    )[
        [
            "measurement_corruption_count",
            "negative_value_clipping_count",
            "realization_seed",
        ]
    ].nunique()

    if not (corruption_consistency == 1).all().all():
        raise ValueError(
            "Measurement corruption consistency failed."
        )

    print("Trajectory count:", len(results_df))
    print("Resource accounting: PASS")
    print("Posterior normalization: PASS")
    print("Corruption consistency: PASS")
    print("Duplicate trajectory check: PASS")

    # -----------------------------------------------------
    # Aggregate metrics.
    # -----------------------------------------------------

    summary_df = build_summary(results_df)

    per_class_df = build_per_class_summary(results_df)

    metadata = build_experiment_metadata(
        data,
        experiment_type,
        levels,
        total_realizations,
        total_trajectories,
    )

    metadata["actual_result_counts"] = {
        "measurement_realizations": int(realization_count),
        "strategy_budget_trajectories": int(len(results_df)),
        "summary_groups": int(len(summary_df)),
        "per_class_rows": int(len(per_class_df)),
    }

    # -----------------------------------------------------
    # Save compressed trajectory output.
    # -----------------------------------------------------

    if experiment_type == "gaussian_noise":

        prefix = "sensor_noise"

    else:

        prefix = "replacement_contamination"

    record_path = (
        output_dir / f"{prefix}_record_results.csv.gz"
    )

    summary_path = (
        output_dir / f"{prefix}_summary.csv"
    )

    per_class_path = (
        output_dir / f"{prefix}_per_class.csv"
    )

    metadata_path = (
        output_dir / f"{prefix}_metadata.json"
    )

    print("\nSaving compressed trajectory output...")

    results_df.to_csv(
        record_path,
        index=False,
        compression={
            "method": "gzip",
            "compresslevel": 9,
            "mtime": 0,
        },
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    per_class_df.to_csv(
        per_class_path,
        index=False,
    )

    metadata["output_files"] = {
        "record_results": record_path.name,
        "summary": summary_path.name,
        "per_class": per_class_path.name,
        "metadata": metadata_path.name,
    }

    write_json(
        metadata_path,
        metadata,
    )

    print("\nEXPERIMENT COMPLETED")
    print("Experiment:", experiment_type)
    print("Realizations:", realization_count)
    print("Trajectories:", len(results_df))
    print("Summary groups:", len(summary_df))
    print("Per-class rows:", len(per_class_df))

    print("\nOUTPUT FILES")
    print(record_path)
    print(summary_path)
    print(per_class_path)
    print(metadata_path)

    del results_df
    del all_results

    gc.collect()

    return summary_df, per_class_df, metadata


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 76)
    print("ROOTCAUSE AI - SPRINT 4.4")
    print("NOISY AND UNRELIABLE TELEMETRY EXPERIMENTS")
    print("=" * 76)

    data = load_experiment_data()

    print("\n[2/7] Initializing resource-aware selector...")

    selector = ResourceAwareSelector(
        probability_data=data["probability_data"],
        cost_model=data["cost_model"],
    )

    print("Selector initialized.")
    print("Strategies:", STRATEGIES)
    print("Budgets:", RESOURCE_BUDGETS)

    initial_entropy = entropy(data["priors"])

    print(
        "Initial fault entropy:",
        round(initial_entropy, 6),
    )

    # -----------------------------------------------------
    # Experiment A: Gaussian noise.
    # -----------------------------------------------------

    print("\n[3/7] EXPERIMENT A: GAUSSIAN NOISE")

    noise_summary, noise_per_class, noise_metadata = (
        run_experiment(
            data=data,
            selector=selector,
            experiment_type="gaussian_noise",
            levels=GAUSSIAN_LEVELS,
            experiment_index=0,
        )
    )

    # -----------------------------------------------------
    # Experiment B: random replacement.
    # -----------------------------------------------------

    print("\n[4/7] EXPERIMENT B: RANDOM REPLACEMENT")

    replacement_summary, replacement_per_class, replacement_metadata = (
        run_experiment(
            data=data,
            selector=selector,
            experiment_type="random_replacement",
            levels=REPLACEMENT_LEVELS,
            experiment_index=1,
        )
    )

    # -----------------------------------------------------
    # Combined aggregate artifacts.
    # -----------------------------------------------------

    print("\n[5/7] Combining aggregate outputs...")

    combined_summary = pd.concat(
        [
            noise_summary,
            replacement_summary,
        ],
        ignore_index=True,
    )

    combined_per_class = pd.concat(
        [
            noise_per_class,
            replacement_per_class,
        ],
        ignore_index=True,
    )

    summary_path = (
        PROJECT_ROOT
        / "reports/sprint4/sensor_corruption_summary.csv"
    )

    per_class_path = (
        PROJECT_ROOT
        / "reports/sprint4/sensor_corruption_per_class.csv"
    )

    metadata_path = (
        PROJECT_ROOT
        / "reports/sprint4/sensor_corruption_experiment_metadata.json"
    )

    combined_summary.to_csv(
        summary_path,
        index=False,
    )

    combined_per_class.to_csv(
        per_class_path,
        index=False,
    )

    combined_metadata = {
        "experiment": "Sprint 4.4 - Combined Sensor Corruption Evaluation",
        "version": "1.0",
        "dataset_sha256": data["dataset_sha256"],
        "evaluation_records": 65,
        "repetitions_per_record_per_condition": 100,
        "gaussian_noise": noise_metadata,
        "random_replacement": replacement_metadata,
        "combined_measurement_realizations": (
            noise_metadata["measurement_realizations"]
            + replacement_metadata["measurement_realizations"]
        ),
        "combined_strategy_budget_trajectories": (
            noise_metadata["strategy_budget_trajectories"]
            + replacement_metadata["strategy_budget_trajectories"]
        ),
        "expected_combined_measurement_realizations": 65000,
        "expected_combined_strategy_budget_trajectories": 1040000,
        "output_files": {
            "summary": summary_path.name,
            "per_class": per_class_path.name,
        },
    }

    if (
        combined_metadata["combined_measurement_realizations"]
        != 65000
    ):
        raise ValueError(
            "Combined measurement realization count mismatch."
        )

    if (
        combined_metadata["combined_strategy_budget_trajectories"]
        != 1040000
    ):
        raise ValueError(
            "Combined trajectory count mismatch."
        )

    write_json(
        metadata_path,
        combined_metadata,
    )

    print("\n[6/7] Combined artifacts saved.")

    print("Summary:", summary_path)
    print("Per-class:", per_class_path)
    print("Metadata:", metadata_path)

    # -----------------------------------------------------
    # Final result display.
    # -----------------------------------------------------

    print("\n[7/7] FINAL EXPERIMENT SUMMARY")

    display_columns = [
        "condition_type",
        "condition_level",
        "resource_budget",
        "strategy",
        "top1_accuracy",
        "top3_accuracy",
        "macro_f1",
        "mean_resource_consumed",
        "mean_tests_completed",
    ]

    print(
        combined_summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 76)
    print("SPRINT 4.4 SIMULATION COMPLETED")
    print("=" * 76)

    print("Gaussian trajectories:", 520000)
    print("Replacement trajectories:", 520000)
    print("Combined trajectories:", 1040000)


if __name__ == "__main__":
    main()

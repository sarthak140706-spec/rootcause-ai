
import hashlib
import json
import math
import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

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

OUTPUT_DIR = (
    PROJECT_ROOT / "reports/sprint4/missing_telemetry"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TEST_IDS = ["T1", "T2", "T3", "T4", "T5"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

MISSINGNESS_LEVELS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]

REPETITIONS_PER_RECORD = 100

RESOURCE_BUDGETS = [2, 3, 5, 7]

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

RANDOM_SEED = 20261222

TOLERANCE = 1e-9


# =========================================================
# GENERAL UTILITIES
# =========================================================

def read_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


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

    return -sum(
        probability * math.log2(probability)
        for probability in probabilities
        if probability > 0
    )


def validate_distribution(probabilities, name):

    if set(probabilities) != set(FAULTS):
        raise ValueError(
            f"{name}: fault classes do not match."
        )

    values = list(probabilities.values())

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > 1
        for value in values
    ):
        raise ValueError(
            f"{name}: invalid probability values."
        )

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=TOLERANCE,
    ):
        raise ValueError(
            f"{name}: probabilities do not sum to one."
        )


# =========================================================
# LOAD AND VALIDATE EXPERIMENTAL DATA
# =========================================================

def load_experiment_data():

    print("[1/6] Loading research artifacts...")

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)
    definitions = read_json(DEFINITIONS_PATH)
    probability_data = read_json(PROBABILITY_PATH)
    cost_model = read_json(COST_MODEL_PATH)

    # -----------------------------------------------------
    # Dataset identity
    # -----------------------------------------------------

    dataset_hash = calculate_sha256(DATA_PATH)

    expected_hash = manifest["dataset_sha256"]

    if dataset_hash != expected_hash:
        raise ValueError(
            "Processed dataset hash does not match "
            "the frozen baseline manifest."
        )

    if definitions["dataset_sha256"] != expected_hash:
        raise ValueError(
            "Diagnostic definitions use a different dataset."
        )

    if cost_model["dataset_sha256"] != expected_hash:
        raise ValueError(
            "Resource cost model uses a different dataset."
        )

    # -----------------------------------------------------
    # Verify the frozen diagnostic methodology
    # -----------------------------------------------------

    methodology = definitions["methodology"]

    if methodology["test_data_used_for_threshold_fitting"]:
        raise ValueError(
            "Held-out data were used for threshold fitting."
        )

    if methodology["training_cohort"] != "normal_train":
        raise ValueError(
            "Unexpected threshold training cohort."
        )

    diagnostic_definitions = definitions["diagnostic_tests"]

    if set(diagnostic_definitions) != set(TEST_IDS):
        raise ValueError(
            "Expected exactly diagnostic tests T1-T5."
        )

    resource_costs = cost_model["cost_model"]["test_costs"]

    if set(resource_costs) != set(TEST_IDS):
        raise ValueError(
            "Resource cost model must contain T1-T5."
        )

    # -----------------------------------------------------
    # Verify training-derived probability model
    # -----------------------------------------------------

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    validate_distribution(
        priors,
        "Training-derived fault priors",
    )

    probability_tests = probability_data["diagnostic_tests"]

    if set(probability_tests) != set(TEST_IDS):
        raise ValueError(
            "Probability model must contain T1-T5."
        )

    for test_id in TEST_IDS:

        for fault in FAULTS:

            likelihoods = probability_tests[
                test_id
            ]["outcomes"][fault]["probabilities"]

            if set(likelihoods) != set(OUTCOMES):
                raise ValueError(
                    f"Invalid outcome set for {test_id}/{fault}."
                )

            values = list(likelihoods.values())

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                or value >= 1
                for value in values
            ):
                raise ValueError(
                    f"Invalid likelihood for {test_id}/{fault}."
                )

            if not math.isclose(
                sum(values),
                1.0,
                abs_tol=TOLERANCE,
            ):
                raise ValueError(
                    f"Likelihood distribution does not sum to "
                    f"one for {test_id}/{fault}."
                )

    # -----------------------------------------------------
    # Verify resource costs
    # -----------------------------------------------------

    for test_id in TEST_IDS:

        cost = resource_costs[test_id]["cost_units"]

        if (
            isinstance(cost, bool)
            or not isinstance(cost, int)
            or cost <= 0
        ):
            raise ValueError(
                f"Invalid cost for {test_id}."
            )

        definition = diagnostic_definitions[test_id]
        resource_definition = resource_costs[test_id]

        if (
            definition["feature"]
            != resource_definition["feature"]
        ):
            raise ValueError(
                f"Feature mismatch for {test_id}."
            )

        if (
            float(definition["lower_boundary"])
            != float(resource_definition["lower_boundary"])
        ):
            raise ValueError(
                f"Lower boundary mismatch for {test_id}."
            )

        if (
            float(definition["upper_boundary"])
            != float(resource_definition["upper_boundary"])
        ):
            raise ValueError(
                f"Upper boundary mismatch for {test_id}."
            )

    # -----------------------------------------------------
    # Verify held-out cohort
    # -----------------------------------------------------

    train_ids = set(
        manifest["cohorts_udi"]["rca_train"]
    )

    test_ids = manifest["cohorts_udi"]["rca_test"]

    if len(test_ids) != 65 or len(set(test_ids)) != 65:
        raise ValueError(
            "Expected 65 unique held-out RCA records."
        )

    if train_ids.intersection(set(test_ids)):
        raise ValueError(
            "RCA training and test cohorts overlap."
        )

    if df["UDI"].duplicated().any():
        raise ValueError(
            "Duplicate UDI identifiers found."
        )

    indexed = df.set_index("UDI", drop=False)

    missing_ids = set(test_ids) - set(indexed.index)

    if missing_ids:
        raise ValueError(
            f"Missing held-out UDI records: {sorted(missing_ids)}"
        )

    rca_test = indexed.loc[test_ids].copy()

    if rca_test[FAULTS].isnull().any().any():
        raise ValueError(
            "Missing fault labels in held-out cohort."
        )

    label_counts = rca_test[FAULTS].sum(axis=1)

    if not (label_counts == 1).all():
        raise ValueError(
            "Expected exactly one active fault per test record."
        )

    y_true = (
        rca_test[FAULTS]
        .idxmax(axis=1)
        .tolist()
    )

    # -----------------------------------------------------
    # Validate experimental specification
    # -----------------------------------------------------

    if cost_model["random_baseline"]["repetitions_per_record"] != (
        REPETITIONS_PER_RECORD
    ):
        raise ValueError(
            "Repetition count differs from frozen cost model."
        )

    if cost_model["random_baseline"]["seed"] != 20261221:
        raise ValueError(
            "Unexpected Sprint 4.1 random baseline seed."
        )

    print("Dataset SHA256: VERIFIED")
    print("Held-out records:", len(rca_test))
    print("Diagnostic tests:", len(diagnostic_definitions))
    print("Fault classes:", len(FAULTS))
    print("Resource costs: VERIFIED")

    return {
        "df": df,
        "manifest": manifest,
        "definitions": definitions,
        "probability_data": probability_data,
        "cost_model": cost_model,
        "priors": priors,
        "diagnostic_tests": probability_tests,
        "rca_test": rca_test,
        "y_true": y_true,
        "dataset_sha256": dataset_hash,
    }


# =========================================================
# SENSOR OUTCOME GENERATION
# =========================================================

def derive_observation(record, test_id, definitions):

    test = definitions["diagnostic_tests"][test_id]

    value = float(record[test["feature"]])

    if not math.isfinite(value):
        raise ValueError(
            f"Non-finite sensor value for {test_id}."
        )

    lower = float(test["lower_boundary"])
    upper = float(test["upper_boundary"])

    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


# =========================================================
# MCAR AVAILABILITY MASK
# =========================================================

def generate_availability_mask(
    missingness_rate,
    seed,
):

    if not 0 <= missingness_rate <= 1:
        raise ValueError(
            "Missingness rate must be between zero and one."
        )

    rng = random.Random(seed)

    return {
        test_id: (
            rng.random() >= missingness_rate
        )
        for test_id in TEST_IDS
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

    current_entropy = entropy(
        [posterior[fault] for fault in FAULTS]
    )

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
    availability_mask,
    missingness_rate,
    repetition,
    strategy,
    budget,
    selector,
    definitions,
    probability_data,
    initial_priors,
    random_seed,
):

    current_priors = initial_priors.copy()

    initial_entropy = entropy(
        [current_priors[fault] for fault in FAULTS]
    )

    remaining_budget = budget

    completed_tests = []
    unavailable_tests = [
        test_id
        for test_id in TEST_IDS
        if not availability_mask[test_id]
    ]

    history = []

    # Independent random selector stream.
    rng = random.Random(random_seed)

    termination_reason = None

    while True:

        # The original selector accepts completed tests.
        # We temporarily include unavailable tests in its
        # exclusion set, without recording them as completed
        # measurements in the experimental results.
        selector_exclusions = (
            completed_tests + unavailable_tests
        )

        selection = selector.select_next_test(
            strategy=strategy,
            priors=current_priors,
            completed_tests=selector_exclusions,
            remaining_budget=remaining_budget,
            rng=rng if strategy == "random_feasible" else None,
        )

        if selection is None:

            available_uncompleted = [
                test_id
                for test_id in TEST_IDS
                if (
                    availability_mask[test_id]
                    and test_id not in completed_tests
                )
            ]

            affordable_uncompleted = [
                test_id
                for test_id in available_uncompleted
                if (
                    selector.costs[test_id]["cost_units"]
                    <= remaining_budget
                )
            ]

            if not available_uncompleted:
                termination_reason = "no_available_tests_remaining"

            elif not affordable_uncompleted:
                termination_reason = "budget_exhausted"

            else:
                raise RuntimeError(
                    "Selector returned no test despite "
                    "available affordable candidates."
                )

            break

        test_id = selection["selected_test"]

        if not availability_mask[test_id]:
            raise RuntimeError(
                "Selector selected an unavailable test."
            )

        if test_id in completed_tests:
            raise RuntimeError(
                "Selector repeated a completed test."
            )

        # Only now is the actual sensor value accessed.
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

    # -----------------------------------------------------
    # Final prediction, including zero-test trajectories
    # -----------------------------------------------------

    final_metrics = calculate_prediction_metrics(
        current_priors,
        actual_fault,
        initial_entropy,
    )

    resource_consumed = budget - remaining_budget

    return {
        "UDI": int(udi),
        "actual_fault": actual_fault,
        "missingness_rate": missingness_rate,
        "repetition": repetition,
        "strategy": strategy,
        "resource_budget": budget,
        "available_test_count": sum(
            availability_mask.values()
        ),
        "unavailable_test_count": len(unavailable_tests),
        "unavailable_tests": ",".join(unavailable_tests),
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

        y_true = group["actual_fault"].tolist()
        y_pred = group["predicted_fault"].tolist()

        macro_f1 = f1_score(
            y_true,
            y_pred,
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


# =========================================================
# PER-CLASS PERFORMANCE
# =========================================================

def build_per_class_summary(results_df):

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
# EXPERIMENT METADATA
# =========================================================

def build_metadata(data):

    class_distribution = (
        pd.Series(data["y_true"])
        .value_counts()
        .reindex(FAULTS, fill_value=0)
        .to_dict()
    )

    return {
        "experiment": (
            "Sprint 4.3 - MCAR Missing Telemetry "
            "Resource-Constrained Diagnosis"
        ),
        "version": "1.0",
        "dataset_sha256": data["dataset_sha256"],
        "evaluation_cohort": "rca_test",
        "evaluation_records": 65,
        "fault_class_distribution": {
            fault: int(count)
            for fault, count in class_distribution.items()
        },
        "missingness": {
            "mechanism": "Missing Completely At Random",
            "levels": MISSINGNESS_LEVELS,
            "repetitions_per_record_per_level": (
                REPETITIONS_PER_RECORD
            ),
            "availability_rule": (
                "Each test independently available with "
                "probability 1 - missingness_rate."
            ),
            "same_mask_across_strategies": True,
            "same_mask_across_budgets": True,
            "random_seed": RANDOM_SEED,
        },
        "resource_budgets": RESOURCE_BUDGETS,
        "resource_costs": {
            test_id: int(
                data["cost_model"]["cost_model"][
                    "test_costs"
                ][test_id]["cost_units"]
            )
            for test_id in TEST_IDS
        },
        "strategies": STRATEGIES,
        "expected_missingness_realizations": (
            65
            * REPETITIONS_PER_RECORD
            * len(MISSINGNESS_LEVELS)
        ),
        "expected_strategy_budget_trajectories": (
            65
            * REPETITIONS_PER_RECORD
            * len(MISSINGNESS_LEVELS)
            * len(STRATEGIES)
            * len(RESOURCE_BUDGETS)
        ),
        "experimental_controls": {
            "training_priors_refitted": False,
            "likelihoods_refitted": False,
            "thresholds_refitted": False,
            "held_out_data_used_for_fitting": False,
            "ground_truth_used_for_test_selection": False,
            "ground_truth_used_for_bayesian_updates": False,
            "missing_measurements_imputed": False,
            "missing_measurements_treated_as_normal": False,
            "unavailable_tests_consume_resource": False,
            "unavailable_tests_update_posterior": False,
            "random_selection_seeded": True,
            "research_only": True,
        },
        "methodological_assumptions": [
            (
                "Sensor availability follows an independent "
                "MCAR mechanism."
            ),
            (
                "Diagnostic outcome likelihoods reuse the "
                "Sprint 2 training-derived probability model."
            ),
            (
                "Diagnostic outcomes are conditionally "
                "independent given the fault hypothesis."
            ),
            (
                "Resource costs are synthetic normalized "
                "experimental units."
            ),
            (
                "Greedy information-gain selection is not "
                "guaranteed to be globally optimal."
            ),
            (
                "The 65-record held-out cohort limits "
                "generalization."
            ),
            (
                "Repeated missingness realizations on the "
                "same UDI are not independent machines."
            ),
        ],
    }


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 76)
    print("ROOTCAUSE AI - SPRINT 4.3")
    print("MCAR MISSING TELEMETRY EXPERIMENT")
    print("=" * 76)

    data = load_experiment_data()

    priors = data["priors"]
    definitions = data["definitions"]
    probability_data = data["probability_data"]
    cost_model = data["cost_model"]
    rca_test = data["rca_test"]
    y_true = data["y_true"]

    selector = ResourceAwareSelector(
        probability_data=probability_data,
        cost_model=cost_model,
    )

    initial_entropy = entropy(
        [priors[fault] for fault in FAULTS]
    )

    print("\n[2/6] Resource-aware selector initialized.")

    print("Strategies:", STRATEGIES)
    print("Budgets:", RESOURCE_BUDGETS)
    print("Missingness levels:", MISSINGNESS_LEVELS)
    print("Initial entropy:", round(initial_entropy, 6))

    all_results = []

    total_realizations = (
        len(rca_test)
        * REPETITIONS_PER_RECORD
        * len(MISSINGNESS_LEVELS)
    )

    realization_count = 0

    print("\n[3/6] Running missingness experiments...")

    for level_index, missingness_rate in enumerate(
        MISSINGNESS_LEVELS
    ):

        print(
            f"\nMissingness level: "
            f"{missingness_rate:.0%}"
        )

        for record_index, (_, record) in enumerate(
            rca_test.iterrows()
        ):

            udi = int(record["UDI"])
            actual_fault = y_true[record_index]

            for repetition in range(
                REPETITIONS_PER_RECORD
            ):

                # One mask shared across every strategy
                # and every budget for this realization.
                mask_seed = (
                    RANDOM_SEED
                    + level_index * 1_000_000
                    + udi * 100
                    + repetition
                )

                availability_mask = (
                    generate_availability_mask(
                        missingness_rate,
                        mask_seed,
                    )
                )

                realization_count += 1

                for budget in RESOURCE_BUDGETS:

                    for strategy_index, strategy in enumerate(
                        STRATEGIES
                    ):

                        random_seed = (
                            mask_seed
                            + 50_000_000
                            + budget * 10_000
                            + strategy_index * 1_000
                        )

                        result = run_diagnosis(
                            record=record,
                            udi=udi,
                            actual_fault=actual_fault,
                            availability_mask=availability_mask,
                            missingness_rate=missingness_rate,
                            repetition=repetition,
                            strategy=strategy,
                            budget=budget,
                            selector=selector,
                            definitions=definitions,
                            probability_data=probability_data,
                            initial_priors=priors,
                            random_seed=random_seed,
                        )

                        result["initial_entropy_bits"] = (
                            initial_entropy
                        )

                        result["mask_seed"] = mask_seed

                        all_results.append(result)

                if realization_count % 1000 == 0:

                    print(
                        f"Processed "
                        f"{realization_count}/"
                        f"{total_realizations} "
                        f"missingness realizations."
                    )

    print("\n[4/6] Validating result counts...")

    results_df = pd.DataFrame(all_results)

    expected_trajectories = (
        total_realizations
        * len(STRATEGIES)
        * len(RESOURCE_BUDGETS)
    )

    if len(results_df) != expected_trajectories:
        raise ValueError(
            f"Expected {expected_trajectories} trajectories, "
            f"received {len(results_df)}."
        )

    if results_df.duplicated(
        subset=[
            "missingness_rate",
            "UDI",
            "repetition",
            "strategy",
            "resource_budget",
        ]
    ).any():
        raise ValueError(
            "Duplicate experimental trajectory detected."
        )

    if not results_df["completed_test_count"].between(
        0, 5
    ).all():
        raise ValueError(
            "Invalid completed test count."
        )

    if (
        results_df["resource_consumed"]
        > results_df["resource_budget"]
    ).any():
        raise ValueError(
            "Resource budget exceeded."
        )

    if (
        results_df["available_test_count"]
        + results_df["unavailable_test_count"]
        != 5
    ).any():
        raise ValueError(
            "Availability accounting failed."
        )

    if (
        results_df["completed_test_count"]
        > results_df["available_test_count"]
    ).any():
        raise ValueError(
            "More tests completed than available."
        )

    if (
        results_df["remaining_budget"]
        + results_df["resource_consumed"]
        != results_df["resource_budget"]
    ).any():
        raise ValueError(
            "Resource accounting failed."
        )

    if not results_df["predicted_fault"].isin(FAULTS).all():
        raise ValueError(
            "Invalid final predicted fault."
        )

    for column in [
        "posterior_TWF",
        "posterior_HDF",
        "posterior_PWF",
        "posterior_OSF",
        "posterior_RNF",
    ]:

        if (
            results_df[column].isna().any()
            or not results_df[column].between(0, 1).all()
        ):
            raise ValueError(
                f"Invalid posterior values in {column}."
            )

    posterior_sum = results_df[
        [
            "posterior_TWF",
            "posterior_HDF",
            "posterior_PWF",
            "posterior_OSF",
            "posterior_RNF",
        ]
    ].sum(axis=1)

    if not (posterior_sum - 1.0).abs().le(
        TOLERANCE
    ).all():
        raise ValueError(
            "Final posterior distributions are not normalized."
        )

    # Verify that each strategy and budget used the same
    # missingness mask for every matching realization.
    mask_counts = results_df.groupby(
        [
            "missingness_rate",
            "UDI",
            "repetition",
            "strategy",
            "resource_budget",
        ]
    )["mask_seed"].nunique()

    if not (mask_counts == 1).all():
        raise ValueError(
            "Missingness mask consistency check failed."
        )

    print("Trajectory count:", len(results_df))
    print("Resource accounting: PASS")
    print("Posterior normalization: PASS")
    print("Missingness accounting: PASS")
    print("Budget constraints: PASS")

    print("\n[5/6] Building aggregate metrics...")

    summary_df = build_summary(results_df)

    per_class_df = build_per_class_summary(
        results_df
    )

    metadata = build_metadata(data)

    metadata["actual_result_counts"] = {
        "missingness_realizations": int(
            total_realizations
        ),
        "strategy_budget_trajectories": int(
            len(results_df)
        ),
        "summary_groups": int(
            len(summary_df)
        ),
        "per_class_rows": int(
            len(per_class_df)
        ),
    }

    metadata["output_files"] = {
        "record_results": (
            "missing_telemetry_record_results.csv"
        ),
        "summary": (
            "missing_telemetry_summary.csv"
        ),
        "per_class": (
            "missing_telemetry_per_class.csv"
        ),
        "metadata": (
            "missingness_experiment_metadata.json"
        ),
    }

    print("\n[6/6] Saving experiment artifacts...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        OUTPUT_DIR
        / "missing_telemetry_record_results.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "missing_telemetry_summary.csv"
    )

    per_class_path = (
        OUTPUT_DIR
        / "missing_telemetry_per_class.csv"
    )

    metadata_path = (
        OUTPUT_DIR
        / "missingness_experiment_metadata.json"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    per_class_df.to_csv(
        per_class_path,
        index=False,
    )

    write_json(
        metadata_path,
        metadata,
    )

    print("\n" + "=" * 76)
    print("SPRINT 4.3 EXPERIMENT COMPLETED")
    print("=" * 76)

    print("\nEXPERIMENT COUNTS")
    print("-" * 50)
    print("Held-out records:", len(rca_test))
    print("Missingness realizations:", total_realizations)
    print("Strategies:", len(STRATEGIES))
    print("Budgets:", len(RESOURCE_BUDGETS))
    print("Total trajectories:", len(results_df))

    print("\nSUMMARY")
    print("-" * 76)

    display_columns = [
        "missingness_rate",
        "resource_budget",
        "strategy",
        "top1_accuracy",
        "top3_accuracy",
        "macro_f1",
        "mean_resource_consumed",
        "mean_tests_completed",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nOUTPUT FILES")
    print(results_path)
    print(summary_path)
    print(per_class_path)
    print(metadata_path)


if __name__ == "__main__":
    main()

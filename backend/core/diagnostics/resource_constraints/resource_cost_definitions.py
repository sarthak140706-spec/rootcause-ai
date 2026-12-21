
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[4]

TEST_DEFINITIONS_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/diagnostic_test_definitions.json"
)

PROBABILITY_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/fault_outcome_probabilities.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT
    / "reports/sprint4/resource_cost_model.json"
)

SPECIFICATION_PATH = (
    PROJECT_ROOT
    / "reports/sprint4/resource_experiment_specification.json"
)

TEST_COSTS = {
    "T1": 1,
    "T2": 1,
    "T3": 2,
    "T4": 2,
    "T5": 3,
}

PRIMARY_BUDGET = 5
ADDITIONAL_BUDGETS = [2, 3, 7]
RANDOM_REPETITIONS = 100
RANDOM_SEED = 20261221

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

STRATEGIES = {
    "adaptive_cost_aware": {
        "description": (
            "Recalculate expected information gain after each "
            "observation and select the highest EIG-per-cost "
            "affordable test."
        ),
        "selection_rule": "dynamic_eig_divided_by_cost",
    },
    "adaptive_eig_only": {
        "description": (
            "Recalculate expected information gain after each "
            "observation and select the highest-EIG affordable test."
        ),
        "selection_rule": "dynamic_eig",
    },
    "fixed_cost_aware": {
        "description": (
            "Follow the initial training-prior EIG-per-cost ranking, "
            "skipping tests that exceed the remaining budget."
        ),
        "selection_rule": "fixed_initial_eig_divided_by_cost",
    },
    "random_feasible": {
        "description": (
            "Randomly select one of the remaining affordable tests."
        ),
        "selection_rule": "uniform_random_affordable_test",
    },
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_source_artifacts(test_data, probability_data):
    definitions = test_data["diagnostic_tests"]
    probability_tests = probability_data["diagnostic_tests"]

    if set(definitions) != set(TEST_COSTS):
        raise ValueError(
            "Diagnostic test IDs do not match the frozen cost model."
        )

    if set(probability_tests) != set(TEST_COSTS):
        raise ValueError(
            "Probability artifact does not contain exactly T1-T5."
        )

    if set(probability_data["training_metadata"]["fault_priors"]) != set(
        FAULTS
    ):
        raise ValueError("Unexpected fault hypothesis classes.")

    if probability_data["dataset_sha256"] != test_data["dataset_sha256"]:
        raise ValueError(
            "Sprint 2 source artifacts have different dataset hashes."
        )

    if test_data["methodology"]["test_data_used_for_threshold_fitting"]:
        raise ValueError(
            "Test data was declared as used for threshold fitting."
        )

    if probability_data["methodology"]["held_out_test_data_used"]:
        raise ValueError(
            "Held-out test data was declared as used for probability fitting."
        )

    for test_id in TEST_COSTS:
        definition = definitions[test_id]
        probability_test = probability_tests[test_id]

        if definition["feature"] != probability_test["feature"]:
            raise ValueError(
                f"Feature mismatch for {test_id}."
            )

        if definition["outcomes"] != OUTCOMES:
            raise ValueError(
                f"Unexpected outcome definitions for {test_id}."
            )

        for fault in FAULTS:
            probabilities = probability_test["outcomes"][fault][
                "probabilities"
            ]

            if set(probabilities) != set(OUTCOMES):
                raise ValueError(
                    f"Invalid outcome likelihoods for {test_id}/{fault}."
                )

            if abs(sum(probabilities.values()) - 1.0) > 1e-9:
                raise ValueError(
                    f"Likelihoods do not sum to one for {test_id}/{fault}."
                )


def build_resource_cost_model(test_data):
    tests = test_data["diagnostic_tests"]

    test_entries = {}

    for test_id in sorted(TEST_COSTS):
        definition = tests[test_id]
        cost = TEST_COSTS[test_id]

        test_entries[test_id] = {
            "name": definition["name"],
            "feature": definition["feature"],
            "unit": definition["unit"],
            "cost_units": cost,
            "lower_boundary": definition["lower_boundary"],
            "upper_boundary": definition["upper_boundary"],
            "outcomes": OUTCOMES,
            "initial_eig_per_cost_unit": None,
        }

    return {
        "experiment": "Sprint 4.1 - Synthetic Diagnostic Resource Cost Model",
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": test_data["dataset_sha256"],
        "cost_model": {
            "type": "synthetic_normalized_fixed_costs",
            "interpretation": (
                "Experimental resource units only. These values do not "
                "represent real industrial prices, time or hardware costs."
            ),
            "test_costs": test_entries,
            "primary_budget_units": PRIMARY_BUDGET,
            "additional_budget_units": ADDITIONAL_BUDGETS,
        },
        "random_baseline": {
            "repetitions_per_record": RANDOM_REPETITIONS,
            "seed": RANDOM_SEED,
            "selection_distribution": "uniform_over_affordable_remaining_tests",
        },
    }


def build_experiment_specification(
    test_data,
    probability_data,
    cost_model,
):
    return {
        "experiment": "Sprint 4.1 - Resource-Constrained Diagnosis Specification",
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_question": (
            "Does cost-aware adaptive diagnostic test selection improve "
            "diagnostic efficiency under a fixed resource budget?"
        ),
        "dataset": {
            "name": "AI4I 2020 Predictive Maintenance Dataset",
            "sha256": probability_data["dataset_sha256"],
            "evaluation_cohort": "rca_test",
            "expected_total_records": 65,
            "fault_hypotheses": FAULTS,
            "held_out_labels_used_for_selection": False,
            "held_out_labels_used_for_probability_updates": False,
        },
        "probability_model": {
            "prior_source": "Sprint 2 training-derived fault priors",
            "likelihood_source": (
                "Sprint 2 training-derived conditional outcome probabilities"
            ),
            "outcome_definitions": "Sprint 2 normal-training quantile boundaries",
            "outcomes": OUTCOMES,
            "thresholds_refitted": False,
            "probabilities_refitted": False,
        },
        "resource_model": {
            "type": "synthetic_normalized_fixed_costs",
            "test_costs": {
                test_id: TEST_COSTS[test_id]
                for test_id in sorted(TEST_COSTS)
            },
            "primary_budget": PRIMARY_BUDGET,
            "additional_budgets": ADDITIONAL_BUDGETS,
            "budget_constraint": (
                "Total selected test cost must not exceed the available budget."
            ),
        },
        "strategies": STRATEGIES,
        "random_baseline": {
            "repetitions_per_record": RANDOM_REPETITIONS,
            "seed": RANDOM_SEED,
            "selection": "Uniform random selection among affordable remaining tests",
        },
        "evaluation": {
            "primary_metrics": [
                "top_1_accuracy",
                "top_3_accuracy",
                "macro_f1",
                "posterior_entropy_bits",
                "entropy_reduction_bits",
                "mean_resource_consumption",
                "budget_utilization",
                "tests_selected",
            ],
            "additional_analysis": [
                "per_class_precision_recall_f1",
                "paired_bootstrap_confidence_intervals",
                "budget_level_comparison",
                "strategy_ablation",
            ],
        },
        "reproducibility": {
            "test_costs_are_fixed": True,
            "random_seed": RANDOM_SEED,
            "random_repetitions_per_record": RANDOM_REPETITIONS,
            "same_held_out_records_for_all_strategies": True,
            "same_sensor_observations_for_matching_tests": True,
        },
        "methodological_limitations": [
            "Synthetic costs are experimental assumptions, not industrial measurements.",
            "Greedy EIG-per-cost selection is not guaranteed to be globally optimal.",
            "Conditional independence between sensor outcomes may be violated.",
            "The 65-record held-out cohort limits generalization.",
            "Random repetitions on the same record are not independent machines.",
        ],
        "source_artifacts": {
            "diagnostic_test_definitions_sha256": sha256_file(
                TEST_DEFINITIONS_PATH
            ),
            "fault_outcome_probabilities_sha256": sha256_file(
                PROBABILITY_PATH
            ),
        },
        "research_only": True,
    }


def main():
    print("=" * 72)
    print("ROOTCAUSE AI - SPRINT 4.1")
    print("RESOURCE-CONSTRAINED EXPERIMENT SPECIFICATION")
    print("=" * 72)

    print("\n[1] Loading Sprint 2 source artifacts...")

    test_data = load_json(TEST_DEFINITIONS_PATH)
    probability_data = load_json(PROBABILITY_PATH)

    print("[2] Validating source compatibility...")

    validate_source_artifacts(test_data, probability_data)

    print("PASS: Five diagnostic tests verified.")
    print("PASS: Five fault hypotheses verified.")
    print("PASS: Outcome likelihood distributions verified.")
    print("PASS: Dataset hashes agree.")
    print("PASS: No held-out fitting declared.")

    print("\n[3] Building synthetic resource-cost model...")

    cost_model = build_resource_cost_model(test_data)

    print("\nTEST COSTS:")

    for test_id, test in cost_model["cost_model"]["test_costs"].items():
        print(
            f"{test_id}: {test['name']} - "
            f"{test['cost_units']} resource units"
        )

    print("\n[4] Building experimental specification...")

    specification = build_experiment_specification(
        test_data,
        probability_data,
        cost_model,
    )

    COST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(COST_MODEL_PATH, "w", encoding="utf-8") as file:
        json.dump(cost_model, file, indent=4)

    with open(SPECIFICATION_PATH, "w", encoding="utf-8") as file:
        json.dump(specification, file, indent=4)

    print("\n[5] Research artifacts saved.")

    print(COST_MODEL_PATH.relative_to(PROJECT_ROOT))
    print(SPECIFICATION_PATH.relative_to(PROJECT_ROOT))

    print("\nSPRINT 4.1 SPECIFICATION GENERATION COMPLETED.")


if __name__ == "__main__":
    main()

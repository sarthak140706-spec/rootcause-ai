
import hashlib
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]

TEST_DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

SPECIFICATION_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_experiment_specification.json"
)

EXPECTED_COSTS = {
    "T1": 1,
    "T2": 1,
    "T3": 2,
    "T4": 2,
    "T5": 3,
}

EXPECTED_BUDGETS = [2, 3, 5, 7]
EXPECTED_PRIMARY_BUDGET = 5
EXPECTED_REPETITIONS = 100
EXPECTED_SEED = 20261221

FAULTS = {"TWF", "HDF", "PWF", "OSF", "RNF"}
OUTCOMES = {"LOW", "NORMAL", "HIGH"}

EXPECTED_STRATEGIES = {
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
}


class ResourceSpecificationValidator:

    def __init__(self):
        self.passed = 0
        self.failed = 0

        self.test_data = None
        self.probability_data = None
        self.cost_model = None
        self.specification = None

    def check(self, description, condition):
        if condition:
            self.passed += 1
            print(f"PASS: {description}")
        else:
            self.failed += 1
            print(f"FAIL: {description}")

    @staticmethod
    def load_json(path):
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def sha256_file(path):
        digest = hashlib.sha256()

        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def load_artifacts(self):

        required_paths = [
            TEST_DEFINITIONS_PATH,
            PROBABILITY_PATH,
            COST_MODEL_PATH,
            SPECIFICATION_PATH,
        ]

        self.check(
            "All four source and research artifacts exist",
            all(path.exists() for path in required_paths),
        )

        if not all(path.exists() for path in required_paths):
            return False

        try:
            self.test_data = self.load_json(TEST_DEFINITIONS_PATH)
            self.probability_data = self.load_json(PROBABILITY_PATH)
            self.cost_model = self.load_json(COST_MODEL_PATH)
            self.specification = self.load_json(SPECIFICATION_PATH)

            self.check(
                "All four JSON artifacts load successfully",
                True,
            )

            return True

        except (json.JSONDecodeError, OSError, TypeError) as error:
            self.check(
                f"All four JSON artifacts load successfully: {error}",
                False,
            )
            return False

    def validate_source_artifacts(self):

        definitions = self.test_data["diagnostic_tests"]
        probability_tests = self.probability_data["diagnostic_tests"]

        self.check(
            "Exactly five diagnostic tests are defined",
            set(definitions) == set(EXPECTED_COSTS),
        )

        self.check(
            "Probability artifact contains the same five tests",
            set(probability_tests) == set(EXPECTED_COSTS),
        )

        self.check(
            "Exactly five fault hypotheses are present",
            set(
                self.probability_data["training_metadata"]["fault_priors"]
            ) == FAULTS,
        )

        self.check(
            "Dataset hashes match across Sprint 2 source artifacts",
            self.test_data["dataset_sha256"]
            == self.probability_data["dataset_sha256"],
        )

        self.check(
            "Probability artifact matches test-definition dataset hash",
            self.cost_model["dataset_sha256"]
            == self.test_data["dataset_sha256"],
        )

        self.check(
            "Experiment specification matches dataset hash",
            self.specification["dataset"]["sha256"]
            == self.test_data["dataset_sha256"],
        )

        self.check(
            "Held-out test data was not used for threshold fitting",
            self.test_data["methodology"][
                "test_data_used_for_threshold_fitting"
            ] is False,
        )

        self.check(
            "Held-out test data was not used for probability fitting",
            self.probability_data["methodology"][
                "held_out_test_data_used"
            ] is False,
        )

        for test_id in sorted(EXPECTED_COSTS):

            definition = definitions[test_id]
            probability_test = probability_tests[test_id]

            self.check(
                f"{test_id} feature matches across source artifacts",
                definition["feature"] == probability_test["feature"],
            )

            self.check(
                f"{test_id} outcome definitions are LOW/NORMAL/HIGH",
                set(definition["outcomes"]) == OUTCOMES,
            )

            for fault in sorted(FAULTS):

                probabilities = probability_test["outcomes"][fault][
                    "probabilities"
                ]

                valid = (
                    set(probabilities) == OUTCOMES
                    and all(
                        isinstance(value, (int, float))
                        and math.isfinite(value)
                        and 0 <= value <= 1
                        for value in probabilities.values()
                    )
                    and math.isclose(
                        sum(probabilities.values()),
                        1.0,
                        abs_tol=1e-9,
                    )
                )

                self.check(
                    f"{test_id}/{fault} likelihood distribution is valid",
                    valid,
                )

    def validate_cost_model(self):

        model = self.cost_model["cost_model"]

        self.check(
            "Correct resource cost model type",
            model["type"] == "synthetic_normalized_fixed_costs",
        )

        self.check(
            "All five tests have cost definitions",
            set(model["test_costs"]) == set(EXPECTED_COSTS),
        )

        for test_id, expected_cost in EXPECTED_COSTS.items():

            entry = model["test_costs"][test_id]

            self.check(
                f"{test_id} assigned cost is correct",
                entry["cost_units"] == expected_cost,
            )

            self.check(
                f"{test_id} feature matches original definition",
                entry["feature"]
                == self.test_data["diagnostic_tests"][test_id]["feature"],
            )

            self.check(
                f"{test_id} boundaries match Sprint 2",
                (
                    entry["lower_boundary"]
                    == self.test_data["diagnostic_tests"][test_id][
                        "lower_boundary"
                    ]
                    and entry["upper_boundary"]
                    == self.test_data["diagnostic_tests"][test_id][
                        "upper_boundary"
                    ]
                ),
            )

            self.check(
                f"{test_id} cost is a positive integer",
                (
                    isinstance(entry["cost_units"], int)
                    and not isinstance(entry["cost_units"], bool)
                    and entry["cost_units"] > 0
                ),
            )

        self.check(
            "Primary budget equals five units",
            model["primary_budget_units"] == EXPECTED_PRIMARY_BUDGET,
        )

        self.check(
            "Additional budgets are 2, 3 and 7",
            model["additional_budget_units"] == [2, 3, 7],
        )

        self.check(
            "Synthetic costs are explicitly distinguished from real prices",
            "not represent real industrial"
            in model["interpretation"],
        )

        self.check(
            "No test has a zero or negative cost",
            all(
                entry["cost_units"] > 0
                for entry in model["test_costs"].values()
            ),
        )

    def validate_budget_feasibility(self):

        costs = EXPECTED_COSTS

        self.check(
            "T4 + T5 exactly consumes primary budget",
            costs["T4"] + costs["T5"] == 5,
        )

        self.check(
            "T4 + T3 + T2 exactly consumes primary budget",
            costs["T4"] + costs["T3"] + costs["T2"] == 5,
        )

        self.check(
            "T5 + T3 exactly consumes primary budget",
            costs["T5"] + costs["T3"] == 5,
        )

        self.check(
            "All five tests exceed primary budget",
            sum(costs.values()) > EXPECTED_PRIMARY_BUDGET,
        )

        self.check(
            "Every declared budget is a positive integer",
            all(
                isinstance(budget, int)
                and not isinstance(budget, bool)
                and budget > 0
                for budget in EXPECTED_BUDGETS
            ),
        )

        self.check(
            "Every test cost fits within at least one declared budget",
            all(
                any(budget >= cost for budget in EXPECTED_BUDGETS)
                for cost in costs.values()
            ),
        )

    def validate_strategies(self):

        strategies = self.specification["strategies"]

        self.check(
            "Exactly four comparison strategies are declared",
            set(strategies) == EXPECTED_STRATEGIES,
        )

        expected_rules = {
            "adaptive_cost_aware": "dynamic_eig_divided_by_cost",
            "adaptive_eig_only": "dynamic_eig",
            "fixed_cost_aware": "fixed_initial_eig_divided_by_cost",
            "random_feasible": "uniform_random_affordable_test",
        }

        for strategy, expected_rule in expected_rules.items():

            self.check(
                f"{strategy} has the correct selection rule",
                strategies[strategy]["selection_rule"] == expected_rule,
            )

            self.check(
                f"{strategy} has a non-empty description",
                bool(strategies[strategy]["description"].strip()),
            )

    def validate_random_baseline(self):

        random_model = self.cost_model["random_baseline"]
        random_spec = self.specification["random_baseline"]

        self.check(
            "Random baseline uses 100 repetitions per record",
            random_model["repetitions_per_record"]
            == EXPECTED_REPETITIONS,
        )

        self.check(
            "Random baseline uses the frozen seed",
            random_model["seed"] == EXPECTED_SEED,
        )

        self.check(
            "Random baseline selects only affordable remaining tests",
            random_model["selection_distribution"]
            == "uniform_over_affordable_remaining_tests",
        )

        self.check(
            "Random baseline configuration agrees across artifacts",
            (
                random_model["repetitions_per_record"]
                == random_spec["repetitions_per_record"]
                and random_model["seed"] == random_spec["seed"]
            ),
        )

    def validate_specification(self):

        spec = self.specification

        self.check(
            "Correct Sprint 4.1 experiment identifier",
            spec["experiment"]
            == "Sprint 4.1 - Resource-Constrained Diagnosis Specification",
        )

        self.check(
            "Specification marked research-only",
            spec["research_only"] is True,
        )

        self.check(
            "Evaluation cohort is rca_test",
            spec["dataset"]["evaluation_cohort"] == "rca_test",
        )

        self.check(
            "Expected held-out cohort size is 65",
            spec["dataset"]["expected_total_records"] == 65,
        )

        self.check(
            "Ground-truth labels excluded from test selection",
            spec["dataset"]["held_out_labels_used_for_selection"] is False,
        )

        self.check(
            "Ground-truth labels excluded from posterior updates",
            spec["dataset"]["held_out_labels_used_for_probability_updates"]
            is False,
        )

        self.check(
            "Original Sprint 2 thresholds are retained",
            spec["probability_model"]["thresholds_refitted"] is False,
        )

        self.check(
            "Original Sprint 2 probabilities are retained",
            spec["probability_model"]["probabilities_refitted"] is False,
        )

        self.check(
            "Primary budget is five units in both artifacts",
            (
                spec["resource_model"]["primary_budget"] == 5
                and self.cost_model["cost_model"]["primary_budget_units"] == 5
            ),
        )

        self.check(
            "Additional budgets are consistent",
            spec["resource_model"]["additional_budgets"] == [2, 3, 7],
        )

        self.check(
            "Budget constraint is documented",
            "must not exceed"
            in spec["resource_model"]["budget_constraint"],
        )

        self.check(
            "All required primary evaluation metrics are declared",
            {
                "top_1_accuracy",
                "top_3_accuracy",
                "macro_f1",
                "posterior_entropy_bits",
                "entropy_reduction_bits",
                "mean_resource_consumption",
                "budget_utilization",
                "tests_selected",
            }.issubset(set(spec["evaluation"]["primary_metrics"])),
        )

        self.check(
            "Conditional independence limitation is documented",
            any(
                "conditional independence" in limitation.lower()
                for limitation in spec["methodological_limitations"]
            ),
        )

        self.check(
            "Greedy selection limitation is documented",
            any(
                "globally optimal" in limitation.lower()
                for limitation in spec["methodological_limitations"]
            ),
        )

    def validate_source_hashes(self):

        source_hashes = self.specification["source_artifacts"]

        actual_test_hash = self.sha256_file(TEST_DEFINITIONS_PATH)
        actual_probability_hash = self.sha256_file(PROBABILITY_PATH)

        self.check(
            "Diagnostic test-definition SHA256 matches source",
            source_hashes["diagnostic_test_definitions_sha256"]
            == actual_test_hash,
        )

        self.check(
            "Fault probability SHA256 matches source",
            source_hashes["fault_outcome_probabilities_sha256"]
            == actual_probability_hash,
        )

    def run(self):

        print("=" * 72)
        print("SPRINT 4.1: INDEPENDENT RESOURCE SPECIFICATION VALIDATION")
        print("=" * 72)

        if not self.load_artifacts():
            print("\nValidation stopped because required artifacts are unavailable.")
            return False

        sections = [
            ("SOURCE ARTIFACT VALIDATION", self.validate_source_artifacts),
            ("RESOURCE COST MODEL", self.validate_cost_model),
            ("BUDGET FEASIBILITY", self.validate_budget_feasibility),
            ("STRATEGY DEFINITIONS", self.validate_strategies),
            ("RANDOM BASELINE", self.validate_random_baseline),
            ("EXPERIMENT SPECIFICATION", self.validate_specification),
            ("SOURCE HASH VALIDATION", self.validate_source_hashes),
        ]

        for title, function in sections:
            print(f"\n[{title}]")
            try:
                function()
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                self.check(
                    f"{title} completed without structural errors: {error}",
                    False,
                )

        print("\n" + "=" * 72)
        print("SPRINT 4.1 VALIDATION SUMMARY")
        print("=" * 72)

        print(f"Checks passed: {self.passed}")
        print(f"Checks failed: {self.failed}")

        if self.failed == 0:
            print("\nSPRINT 4.1 VALIDATION: ALL CHECKS PASSED")
            return True

        print("\nSPRINT 4.1 VALIDATION: FAILED")
        return False


def main():

    validator = ResourceSpecificationValidator()

    if not validator.run():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

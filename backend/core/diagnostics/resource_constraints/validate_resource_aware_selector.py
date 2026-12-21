
import json
import math
import random
from pathlib import Path

from backend.core.diagnostics.resource_constraints.resource_aware_selector import (
    ResourceAwareSelector,
    calculate_expected_information_gain,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

EXPECTED_EIG = {
    "T1": 0.068521134,
    "T2": 0.079510498,
    "T3": 0.344133004,
    "T4": 0.459224145,
    "T5": 0.533578738,
}

EXPECTED_COST_RANKING = ["T4", "T5", "T3", "T2", "T1"]

EXPECTED_INITIAL_SELECTIONS = {
    "adaptive_cost_aware": "T4",
    "adaptive_eig_only": "T5",
    "fixed_cost_aware": "T4",
    "random_feasible": "T1",
}

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]


class SelectorValidator:

    def __init__(self):
        self.passed = 0
        self.failed = 0

        with open(PROBABILITY_PATH, encoding="utf-8") as file:
            self.probability_data = json.load(file)

        with open(COST_MODEL_PATH, encoding="utf-8") as file:
            self.cost_model = json.load(file)

        self.selector = ResourceAwareSelector(
            self.probability_data,
            self.cost_model,
        )

    def check(self, description, condition):
        if condition:
            self.passed += 1
            print(f"PASS: {description}")
        else:
            self.failed += 1
            print(f"FAIL: {description}")

    def expect_error(self, description, function):
        try:
            function()
            self.check(description, False)
        except (ValueError, ArithmeticError):
            self.check(description, True)

    def independent_mutual_information(self, priors, test_id):

        likelihoods = self.probability_data[
            "diagnostic_tests"
        ][test_id]["outcomes"]

        mutual_information = 0.0

        for fault in FAULTS:
            for outcome in OUTCOMES:

                joint = (
                    priors[fault]
                    * likelihoods[fault]["probabilities"][outcome]
                )

                marginal_outcome = sum(
                    priors[other_fault]
                    * likelihoods[other_fault]["probabilities"][outcome]
                    for other_fault in FAULTS
                )

                if joint <= 0 or marginal_outcome <= 0:
                    continue

                mutual_information += joint * math.log2(
                    likelihoods[fault]["probabilities"][outcome]
                    / marginal_outcome
                )

        return mutual_information

    def validate_eig(self):

        print("\n[1] INDEPENDENT INFORMATION-GAIN VALIDATION")

        priors = self.selector.initial_priors

        for test_id in ["T1", "T2", "T3", "T4", "T5"]:

            selector_eig = calculate_expected_information_gain(
                priors,
                test_id,
                self.probability_data,
            )

            independent_eig = self.independent_mutual_information(
                priors,
                test_id,
            )

            self.check(
                f"{test_id} EIG matches independent mutual information",
                math.isclose(
                    selector_eig,
                    independent_eig,
                    abs_tol=1e-10,
                ),
            )

            self.check(
                f"{test_id} EIG matches Sprint 2 reference",
                math.isclose(
                    selector_eig,
                    EXPECTED_EIG[test_id],
                    abs_tol=1e-6,
                ),
            )

    def validate_initial_ranking(self):

        print("\n[2] INITIAL COST-AWARE RANKING")

        self.check(
            "Fixed ranking matches T4 > T5 > T3 > T2 > T1",
            self.selector.fixed_cost_ranking
            == EXPECTED_COST_RANKING,
        )

        for strategy in STRATEGIES:

            result = self.selector.select_next_test(
                strategy=strategy,
                priors=self.selector.initial_priors,
                completed_tests=set(),
                remaining_budget=5,
                rng=random.Random(20261221),
            )

            self.check(
                f"{strategy} initial selection is correct",
                result["selected_test"]
                == EXPECTED_INITIAL_SELECTIONS[strategy],
            )

            self.check(
                f"{strategy} initial selection respects budget",
                result["resource_cost"] <= 5
                and result["remaining_budget_after"] >= 0,
            )

    def validate_affordability(self):

        print("\n[3] AFFORDABILITY VALIDATION")

        expected = {
            0: [],
            1: ["T1", "T2"],
            2: ["T1", "T2", "T3", "T4"],
            3: ["T1", "T2", "T3", "T4", "T5"],
            5: ["T1", "T2", "T3", "T4", "T5"],
            7: ["T1", "T2", "T3", "T4", "T5"],
        }

        for budget, expected_tests in expected.items():

            actual = self.selector.get_affordable_tests(
                completed_tests=set(),
                remaining_budget=budget,
            )

            self.check(
                f"Budget {budget} affordability is correct",
                actual == expected_tests,
            )

        actual_after_completion = self.selector.get_affordable_tests(
            completed_tests={"T1", "T4"},
            remaining_budget=3,
        )

        self.check(
            "Completed tests are excluded from affordable tests",
            actual_after_completion == ["T2", "T3", "T5"],
        )

    def validate_sequential_selection(self):

        print("\n[4] SEQUENTIAL ADAPTIVE SELECTION")

        priors = dict(self.selector.initial_priors)

        first = self.selector.select_next_test(
            strategy="adaptive_cost_aware",
            priors=priors,
            completed_tests=set(),
            remaining_budget=5,
        )

        selected = first["selected_test"]
        cost = first["resource_cost"]
        remaining = first["remaining_budget_after"]

        likelihoods = self.probability_data[
            "diagnostic_tests"
        ][selected]["outcomes"]

        observed_outcome = "HIGH"

        unnormalized = {
            fault: (
                priors[fault]
                * likelihoods[fault]["probabilities"][observed_outcome]
            )
            for fault in FAULTS
        }

        normalizer = sum(unnormalized.values())

        posterior = {
            fault: value / normalizer
            for fault, value in unnormalized.items()
        }

        self.check(
            "Illustrative Bayesian posterior sums to one",
            math.isclose(sum(posterior.values()), 1.0, abs_tol=1e-10),
        )

        second = self.selector.select_next_test(
            strategy="adaptive_cost_aware",
            priors=posterior,
            completed_tests={selected},
            remaining_budget=remaining,
        )

        self.check(
            "Second selection excludes the completed test",
            second is None or second["selected_test"] != selected,
        )

        self.check(
            "Second selection respects remaining budget",
            second is None
            or second["resource_cost"] <= remaining,
        )

        self.check(
            "Sequential budget accounting is consistent",
            cost + (
                second["resource_cost"] if second else 0
            ) <= 5,
        )

        if second is not None:

            independent = calculate_expected_information_gain(
                posterior,
                second["selected_test"],
                self.probability_data,
            )

            self.check(
                "Sequential EIG is recalculated using updated priors",
                math.isclose(
                    second["information_gain_bits"],
                    independent,
                    abs_tol=1e-12,
                ),
            )

    def validate_budget_exhaustion(self):

        print("\n[5] BUDGET EXHAUSTION")

        result = self.selector.select_next_test(
            strategy="adaptive_cost_aware",
            priors=self.selector.initial_priors,
            completed_tests=set(),
            remaining_budget=0,
        )

        self.check(
            "Selector returns None when no test is affordable",
            result is None,
        )

        result = self.selector.select_next_test(
            strategy="adaptive_cost_aware",
            priors=self.selector.initial_priors,
            completed_tests={"T1", "T2", "T3", "T4", "T5"},
            remaining_budget=5,
        )

        self.check(
            "Selector returns None when all tests are completed",
            result is None,
        )

    def validate_invalid_inputs(self):

        print("\n[6] INVALID INPUT VALIDATION")

        self.expect_error(
            "Unknown strategy is rejected",
            lambda: self.selector.select_next_test(
                "unknown_strategy",
                self.selector.initial_priors,
                set(),
                5,
            ),
        )

        self.expect_error(
            "Negative budget is rejected",
            lambda: self.selector.select_next_test(
                "adaptive_cost_aware",
                self.selector.initial_priors,
                set(),
                -1,
            ),
        )

        self.expect_error(
            "Boolean budget is rejected",
            lambda: self.selector.select_next_test(
                "adaptive_cost_aware",
                self.selector.initial_priors,
                set(),
                True,
            ),
        )

        self.expect_error(
            "Duplicate completed tests are rejected",
            lambda: self.selector.select_next_test(
                "adaptive_cost_aware",
                self.selector.initial_priors,
                ["T1", "T1"],
                5,
            ),
        )

        self.expect_error(
            "Unknown completed test is rejected",
            lambda: self.selector.select_next_test(
                "adaptive_cost_aware",
                self.selector.initial_priors,
                {"T9"},
                5,
            ),
        )

        self.expect_error(
            "Random strategy without RNG is rejected",
            lambda: self.selector.select_next_test(
                "random_feasible",
                self.selector.initial_priors,
                set(),
                5,
            ),
        )

    def validate_random_reproducibility(self):

        print("\n[7] RANDOM BASELINE REPRODUCIBILITY")

        result_a = self.selector.select_next_test(
            strategy="random_feasible",
            priors=self.selector.initial_priors,
            completed_tests=set(),
            remaining_budget=5,
            rng=random.Random(20261221),
        )

        result_b = self.selector.select_next_test(
            strategy="random_feasible",
            priors=self.selector.initial_priors,
            completed_tests=set(),
            remaining_budget=5,
            rng=random.Random(20261221),
        )

        self.check(
            "Identical seeds reproduce the same random selection",
            result_a["selected_test"] == result_b["selected_test"],
        )

    def run(self):

        print("=" * 72)
        print("SPRINT 4.2: INDEPENDENT RESOURCE-AWARE SELECTOR VALIDATION")
        print("=" * 72)

        sections = [
            self.validate_eig,
            self.validate_initial_ranking,
            self.validate_affordability,
            self.validate_sequential_selection,
            self.validate_budget_exhaustion,
            self.validate_invalid_inputs,
            self.validate_random_reproducibility,
        ]

        for section in sections:
            try:
                section()
            except (KeyError, TypeError, ValueError, ArithmeticError) as error:
                self.check(
                    f"{section.__name__} completed without errors: {error}",
                    False,
                )

        print("\n" + "=" * 72)
        print("SPRINT 4.2 VALIDATION SUMMARY")
        print("=" * 72)

        print(f"Checks passed: {self.passed}")
        print(f"Checks failed: {self.failed}")

        if self.failed == 0:
            print("\nSPRINT 4.2 SELECTOR VALIDATION: ALL CHECKS PASSED")
            return True

        print("\nSPRINT 4.2 SELECTOR VALIDATION: FAILED")
        return False


def main():

    validator = SelectorValidator()

    if not validator.run():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

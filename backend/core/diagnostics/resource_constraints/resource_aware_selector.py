
import json
import math
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

COST_MODEL_PATH = (
    PROJECT_ROOT / "reports/sprint4/resource_cost_model.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]
TEST_IDS = ["T1", "T2", "T3", "T4", "T5"]

STRATEGIES = {
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
}


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_probability_distribution(probabilities, name):

    if not isinstance(probabilities, dict):
        raise ValueError(f"{name} must be a dictionary.")

    if set(probabilities) != set(FAULTS):
        raise ValueError(f"{name} must contain exactly five fault classes.")

    values = list(probabilities.values())

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError(f"{name} contains invalid probabilities.")

    if not math.isclose(sum(values), 1.0, abs_tol=1e-9):
        raise ValueError(f"{name} must sum to one.")


def calculate_entropy(probabilities):

    validate_probability_distribution(
        probabilities,
        "Fault probability distribution",
    )

    entropy = 0.0

    for probability in probabilities.values():

        if probability > 0:
            entropy -= probability * math.log2(probability)

    return entropy


def validate_observation_model(probability_data, test_id):

    if test_id not in probability_data["diagnostic_tests"]:
        raise ValueError(f"Unknown diagnostic test: {test_id}")

    test_data = probability_data["diagnostic_tests"][test_id]["outcomes"]

    for fault in FAULTS:

        if fault not in test_data:
            raise ValueError(f"Missing {fault} likelihood for {test_id}.")

        likelihoods = test_data[fault]["probabilities"]

        if set(likelihoods) != set(OUTCOMES):
            raise ValueError(
                f"Invalid outcome categories for {test_id}/{fault}."
            )

        values = list(likelihoods.values())

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in values
        ):
            raise ValueError(
                f"Invalid likelihood values for {test_id}/{fault}."
            )

        if not math.isclose(sum(values), 1.0, abs_tol=1e-9):
            raise ValueError(
                f"Likelihoods do not sum to one for {test_id}/{fault}."
            )


def calculate_expected_information_gain(
    priors,
    test_id,
    probability_data,
):
    """
    Calculates expected information gain in bits.

    Uses the current fault priors and the training-derived
    conditional outcome likelihoods.
    """

    validate_probability_distribution(priors, "Current priors")
    validate_observation_model(probability_data, test_id)

    initial_entropy = calculate_entropy(priors)

    test_outcomes = probability_data["diagnostic_tests"][
        test_id
    ]["outcomes"]

    expected_posterior_entropy = 0.0

    for outcome in OUTCOMES:

        outcome_probability = 0.0

        for fault in FAULTS:

            likelihood = test_outcomes[fault]["probabilities"][outcome]

            outcome_probability += priors[fault] * likelihood

        if outcome_probability <= 0:
            continue

        posterior = {}

        for fault in FAULTS:

            likelihood = test_outcomes[fault]["probabilities"][outcome]

            posterior[fault] = (
                priors[fault] * likelihood / outcome_probability
            )

        posterior_entropy = calculate_entropy(posterior)

        expected_posterior_entropy += (
            outcome_probability * posterior_entropy
        )

    information_gain = (
        initial_entropy - expected_posterior_entropy
    )

    # Small negative values can arise from floating-point arithmetic.
    if information_gain < 0 and information_gain > -1e-10:
        information_gain = 0.0

    if information_gain < 0:
        raise ArithmeticError(
            f"Negative expected information gain for {test_id}: "
            f"{information_gain}"
        )

    return information_gain


class ResourceAwareSelector:

    def __init__(self, probability_data, cost_model):

        self.probability_data = probability_data

        self.costs = cost_model["cost_model"]["test_costs"]

        if set(self.costs) != set(TEST_IDS):
            raise ValueError("Cost model must define exactly T1-T5.")

        for test_id in TEST_IDS:

            cost = self.costs[test_id]["cost_units"]

            if (
                isinstance(cost, bool)
                or not isinstance(cost, int)
                or cost <= 0
            ):
                raise ValueError(
                    f"Invalid resource cost for {test_id}."
                )

        self.initial_priors = (
            probability_data["training_metadata"]["fault_priors"]
        )

        validate_probability_distribution(
            self.initial_priors,
            "Initial training priors",
        )

        # Calculate the fixed initial ranking once.
        self.initial_information_gain = {}
        self.initial_cost_scores = {}

        for test_id in TEST_IDS:

            eig = calculate_expected_information_gain(
                self.initial_priors,
                test_id,
                self.probability_data,
            )

            cost = self.costs[test_id]["cost_units"]

            self.initial_information_gain[test_id] = eig
            self.initial_cost_scores[test_id] = eig / cost

        self.fixed_cost_ranking = sorted(
            TEST_IDS,
            key=lambda test_id: (
                -self.initial_cost_scores[test_id],
                test_id,
            ),
        )

    def validate_selection_inputs(
        self,
        strategy,
        priors,
        completed_tests,
        remaining_budget,
    ):

        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")

        validate_probability_distribution(priors, "Current priors")

        if not isinstance(completed_tests, (set, list, tuple)):
            raise ValueError("completed_tests must be a collection.")

        if not set(completed_tests).issubset(set(TEST_IDS)):
            raise ValueError("Unknown completed test ID.")

        if len(completed_tests) != len(set(completed_tests)):
            raise ValueError("Duplicate completed tests are not allowed.")

        if (
            isinstance(remaining_budget, bool)
            or not isinstance(remaining_budget, int)
            or remaining_budget < 0
        ):
            raise ValueError(
                "Remaining budget must be a non-negative integer."
            )

    def get_affordable_tests(
        self,
        completed_tests,
        remaining_budget,
    ):

        completed = set(completed_tests)

        return [
            test_id
            for test_id in TEST_IDS
            if (
                test_id not in completed
                and self.costs[test_id]["cost_units"] <= remaining_budget
            )
        ]

    def select_next_test(
        self,
        strategy,
        priors,
        completed_tests,
        remaining_budget,
        rng=None,
    ):
        """
        Returns a selection dictionary.

        Returns None when no remaining test is affordable.
        """

        self.validate_selection_inputs(
            strategy,
            priors,
            completed_tests,
            remaining_budget,
        )

        affordable = self.get_affordable_tests(
            completed_tests,
            remaining_budget,
        )

        if not affordable:
            return None

        current_eig = {}

        for test_id in affordable:

            current_eig[test_id] = (
                calculate_expected_information_gain(
                    priors,
                    test_id,
                    self.probability_data,
                )
            )

        selected_test = None

        if strategy == "adaptive_cost_aware":

            selected_test = max(
                affordable,
                key=lambda test_id: (
                    current_eig[test_id]
                    / self.costs[test_id]["cost_units"],
                    current_eig[test_id],
                    -TEST_IDS.index(test_id),
                ),
            )

        elif strategy == "adaptive_eig_only":

            selected_test = max(
                affordable,
                key=lambda test_id: (
                    current_eig[test_id],
                    -TEST_IDS.index(test_id),
                ),
            )

        elif strategy == "fixed_cost_aware":

            for test_id in self.fixed_cost_ranking:

                if test_id in affordable:
                    selected_test = test_id
                    break

        elif strategy == "random_feasible":

            if rng is None:
                raise ValueError(
                    "random_feasible requires an explicit random.Random instance."
                )

            selected_test = rng.choice(sorted(affordable))

        cost = self.costs[selected_test]["cost_units"]

        eig = current_eig[selected_test]

        return {
            "strategy": strategy,
            "selected_test": selected_test,
            "information_gain_bits": eig,
            "resource_cost": cost,
            "remaining_budget_before": remaining_budget,
            "remaining_budget_after": remaining_budget - cost,
            "affordable_tests": sorted(affordable),
            "completed_tests_before": sorted(completed_tests),
            "fixed_initial_cost_rank": (
                self.fixed_cost_ranking.index(selected_test) + 1
            ),
            "current_information_gain_per_cost": eig / cost,
        }


def main():

    print("=" * 72)
    print("SPRINT 4.2: RESOURCE-AWARE DIAGNOSTIC SELECTOR")
    print("=" * 72)

    probability_data = load_json(PROBABILITY_PATH)
    cost_model = load_json(COST_MODEL_PATH)

    selector = ResourceAwareSelector(
        probability_data,
        cost_model,
    )

    print("\n[1] FIXED INITIAL COST-AWARE RANKING")

    for rank, test_id in enumerate(
        selector.fixed_cost_ranking,
        start=1,
    ):

        eig = selector.initial_information_gain[test_id]
        cost = selector.costs[test_id]["cost_units"]
        score = selector.initial_cost_scores[test_id]

        print(
            f"{rank}. {test_id} | "
            f"EIG={eig:.6f} bits | "
            f"Cost={cost} | "
            f"EIG/Cost={score:.6f}"
        )

    print("\n[2] INITIAL SELECTION WITH FIVE RESOURCE UNITS")

    for strategy in sorted(STRATEGIES):

        rng = random.Random(20261221)

        result = selector.select_next_test(
            strategy=strategy,
            priors=selector.initial_priors,
            completed_tests=set(),
            remaining_budget=5,
            rng=rng,
        )

        print(
            f"{strategy}: "
            f"{result['selected_test']} "
            f"(cost={result['resource_cost']}, "
            f"remaining={result['remaining_budget_after']})"
        )

    print("\n[3] AFFORDABILITY CHECK")

    for budget in [2, 3, 5, 7]:

        affordable = selector.get_affordable_tests(
            completed_tests=set(),
            remaining_budget=budget,
        )

        print(
            f"Budget {budget}: "
            f"{', '.join(affordable) if affordable else 'No affordable tests'}"
        )

    print("\nRESOURCE-AWARE SELECTOR INITIALIZATION COMPLETED.")


if __name__ == "__main__":
    main()

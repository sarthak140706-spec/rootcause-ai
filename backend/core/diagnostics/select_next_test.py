
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

INFORMATION_GAIN_PATH = (
    PROJECT_ROOT / "reports/sprint2/information_gain_results.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TOLERANCE = 1e-9


def validate_priors(priors):
    """Validate the current fault probability distribution."""

    if set(priors) != set(FAULTS):
        raise ValueError("Fault hypothesis classes do not match.")

    values = list(priors.values())

    if any(not isinstance(p, (int, float)) for p in values):
        raise ValueError("Fault probabilities must be numeric.")

    if any(not math.isfinite(p) or p < 0 or p > 1 for p in values):
        raise ValueError("Invalid fault probability.")

    if not math.isclose(
        sum(values), 1.0, abs_tol=TOLERANCE
    ):
        raise ValueError("Fault probabilities must sum to 1.")


def select_next_test(
    current_priors,
    completed_tests=None
):
    """
    Select the remaining diagnostic test with maximum
    expected information gain.

    The current implementation uses precomputed EIG values
    when the priors match the original training priors.

    If priors change, EIG is recalculated using the conditional
    outcome probabilities.
    """

    if completed_tests is None:
        completed_tests = []

    if not isinstance(completed_tests, (list, tuple, set)):
        raise ValueError("completed_tests must be a list, tuple or set.")

    validate_priors(current_priors)

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    with open(INFORMATION_GAIN_PATH, encoding="utf-8") as file:
        information_data = json.load(file)

    diagnostic_tests = probability_data["diagnostic_tests"]

    all_test_ids = set(diagnostic_tests)

    completed_tests = set(completed_tests)

    invalid_tests = completed_tests - all_test_ids

    if invalid_tests:
        raise ValueError(
            f"Unknown completed test IDs: {sorted(invalid_tests)}"
        )

    remaining_tests = all_test_ids - completed_tests

    if not remaining_tests:
        return {
            "status": "all_tests_completed",
            "selected_test": None,
            "completed_tests": sorted(completed_tests),
            "remaining_test_count": 0,
            "ranking": []
        }

    original_priors = (
        probability_data["training_metadata"]["fault_priors"]
    )

    priors_unchanged = all(
        math.isclose(
            current_priors[f],
            original_priors[f],
            abs_tol=TOLERANCE
        )
        for f in FAULTS
    )

    original_eig = {
        item["test_id"]: item["expected_information_gain_bits"]
        for item in information_data["ranking"]
    }

    def entropy(probabilities):
        return -sum(
            p * math.log2(p)
            for p in probabilities
            if p > 0
        )

    initial_entropy = entropy(
        [current_priors[f] for f in FAULTS]
    )

    ranking = []

    for test_id in remaining_tests:

        test_data = diagnostic_tests[test_id]

        if priors_unchanged:
            eig = original_eig[test_id]

        else:
            expected_posterior_entropy = 0.0

            for outcome in ["LOW", "NORMAL", "HIGH"]:

                marginal = sum(
                    current_priors[fault]
                    * test_data["outcomes"][fault]["probabilities"][outcome]
                    for fault in FAULTS
                )

                if marginal <= 0:
                    continue

                posterior = [
                    current_priors[fault]
                    * test_data["outcomes"][fault]["probabilities"][outcome]
                    / marginal
                    for fault in FAULTS
                ]

                expected_posterior_entropy += (
                    marginal * entropy(posterior)
                )

            eig = initial_entropy - expected_posterior_entropy
            eig = max(0.0, eig)

        ranking.append({
            "test_id": test_id,
            "test_name": test_data["name"],
            "feature": test_data["feature"],
            "expected_information_gain_bits": eig
        })

    ranking.sort(
        key=lambda item: (
            -item["expected_information_gain_bits"],
            item["test_id"]
        )
    )

    for rank, item in enumerate(ranking, start=1):
        item["rank"] = rank

    selected = ranking[0]

    return {
        "status": "test_selected",
        "selection_method": "maximum_expected_information_gain",
        "selected_test": selected,
        "completed_tests": sorted(completed_tests),
        "remaining_test_count": len(remaining_tests),
        "ranking": ranking
    }


def main():

    print("=" * 60)
    print("ROOTCAUSE AI - SPRINT 2.4")
    print("ADAPTIVE DIAGNOSTIC TEST SELECTION")
    print("=" * 60)

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        data = json.load(file)

    priors = data["training_metadata"]["fault_priors"]

    print("\n[1/3] Selecting the first diagnostic test...")

    result = select_next_test(priors)

    print("\nDIAGNOSTIC RANKING:")

    for item in result["ranking"]:
        print(
            f"Rank {item['rank']}: "
            f"{item['test_name']} - "
            f"{item['expected_information_gain_bits']:.6f} bits"
        )

    print("\nSELECTED TEST:")
    print(result["selected_test"]["test_name"])

    print("\n[2/3] Simulating a completed test...")

    second_result = select_next_test(
        priors,
        completed_tests=["T5"]
    )

    print("Previously completed: T5")
    print(
        "Next selected test:",
        second_result["selected_test"]["test_name"]
    )

    print("\n[3/3] Checking exhausted test handling...")

    exhausted_result = select_next_test(
        priors,
        completed_tests=["T1", "T2", "T3", "T4", "T5"]
    )

    assert exhausted_result["status"] == "all_tests_completed"
    assert exhausted_result["selected_test"] is None

    print("All-tests-completed condition verified.")

    print("\nSPRINT 2.4 SELECTOR EXECUTION COMPLETED.")


if __name__ == "__main__":
    main()

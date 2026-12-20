
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DIAGNOSTICS_PATH = PROJECT_ROOT / "backend/core/diagnostics"
PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

sys.path.insert(0, str(DIAGNOSTICS_PATH))

from run_adaptive_diagnosis import run_adaptive_diagnosis
from select_next_test import select_next_test
from update_fault_probabilities import update_fault_probabilities


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def get_likelihoods(probability_data):
    """Extract P(outcome | fault, test) from the actual JSON schema."""

    likelihoods = {}

    for test_id, test_data in probability_data["diagnostic_tests"].items():

        likelihoods[test_id] = {}

        for fault, fault_data in test_data["outcomes"].items():

            likelihoods[test_id][fault] = (
                fault_data["probabilities"]
            )

    return likelihoods


def independent_bayesian_update(priors, test_id, outcome, likelihoods):

    numerators = {
        fault: priors[fault] * likelihoods[test_id][fault][outcome]
        for fault in priors
    }

    evidence = sum(numerators.values())

    check(evidence > 0, "Evidence probability must be positive.")

    return {
        fault: value / evidence
        for fault, value in numerators.items()
    }


def main():

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    priors = probability_data["training_metadata"]["fault_priors"]
    likelihoods = get_likelihoods(probability_data)

    observations = {
        "T1": "NORMAL",
        "T2": "NORMAL",
        "T3": "LOW",
        "T4": "HIGH",
        "T5": "HIGH"
    }

    print("\nSPRINT 2.5: ADAPTIVE ENGINE VALIDATION")
    print("-" * 45)

    # 1. Complete diagnostic execution.
    result = run_adaptive_diagnosis(
        initial_priors=priors,
        observations_by_test=observations,
        max_tests=5
    )

    check(result["status"] == "completed", "Execution did not complete.")
    check(result["tests_completed"] == 5, "Not all five tests completed.")
    check(len(result["diagnostic_history"]) == 5, "Incorrect history length.")

    print("[1/7] PASS: All five diagnostic tests completed.")

    # 2. Duplicate test prevention.
    completed = result["completed_test_ids"]

    check(
        len(completed) == len(set(completed)),
        "Duplicate diagnostic test detected."
    )

    check(
        set(completed) == {"T1", "T2", "T3", "T4", "T5"},
        "Incorrect completed test set."
    )

    print("[2/7] PASS: No diagnostic test was repeated.")

    # 3. Posterior distribution validation.
    for record in result["diagnostic_history"]:

        posterior = record["posterior_probabilities"]

        check(
            abs(sum(posterior.values()) - 1.0) < 1e-10,
            "Posterior probabilities do not sum to one."
        )

        check(
            all(0 <= value <= 1 for value in posterior.values()),
            "Invalid posterior probability."
        )

    print("[3/7] PASS: All posterior distributions are valid.")

    # 4. Adaptive selection consistency.
    current_priors = priors.copy()
    completed_so_far = []

    for record in result["diagnostic_history"]:

        expected = select_next_test(
            current_priors=current_priors,
            completed_tests=completed_so_far
        )

        actual_id = record["selected_test"]["test_id"]
        expected_id = expected["selected_test"]["test_id"]

        check(
            actual_id == expected_id,
            "Selection does not match adaptive information-gain ranking."
        )

        update = update_fault_probabilities(
            current_priors=current_priors,
            test_id=actual_id,
            observed_outcome=record["observed_outcome"]
        )

        current_priors = update["posterior_probabilities"]
        completed_so_far.append(actual_id)

    print("[4/7] PASS: Every selection matches the adaptive selector.")

    # 5. Independent sequential Bayesian verification.
    current_priors = priors.copy()

    for record in result["diagnostic_history"]:

        test_id = record["selected_test"]["test_id"]
        outcome = record["observed_outcome"]

        independent = independent_bayesian_update(
            current_priors,
            test_id,
            outcome,
            likelihoods
        )

        actual = record["posterior_probabilities"]

        for fault in independent:

            check(
                abs(independent[fault] - actual[fault]) < 1e-10,
                f"Bayesian calculation mismatch for {fault}."
            )

        current_priors = independent

    print("[5/7] PASS: Sequential Bayesian updates independently verified.")

    # 6. Missing observations must be rejected.
    try:
        run_adaptive_diagnosis(
            initial_priors=priors,
            observations_by_test={},
            max_tests=5
        )

        raise AssertionError("Missing observation was not rejected.")

    except ValueError:
        print("[6/7] PASS: Missing diagnostic observations are rejected.")

    # 7. Invalid max_tests values must be rejected.
    invalid_values = [0, 6, -1, 1.5, "5", True, False, None]

    for invalid in invalid_values:

        try:
            run_adaptive_diagnosis(
                initial_priors=priors,
                observations_by_test=observations,
                max_tests=invalid
            )

            raise AssertionError(
                f"Invalid max_tests accepted: {invalid!r}"
            )

        except ValueError:
            pass

    print("[7/7] PASS: Invalid max_tests values are rejected.")

    print("\nALL SEVEN VALIDATION CHECKS PASSED.")
    print("SPRINT 2.5 VALIDATION SUCCESSFUL.")


if __name__ == "__main__":
    main()

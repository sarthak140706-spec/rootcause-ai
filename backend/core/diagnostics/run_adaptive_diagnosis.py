
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DIAGNOSTICS_PATH = (
    PROJECT_ROOT / "backend/core/diagnostics"
)

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

sys.path.insert(0, str(DIAGNOSTICS_PATH))

from select_next_test import select_next_test
from update_fault_probabilities import update_fault_probabilities


def run_adaptive_diagnosis(
    initial_priors,
    observations_by_test,
    max_tests=5
):
    """
    Run sequential adaptive diagnostic test selection.

    Observations are supplied externally.
    The function does not access fault labels or infer
    observations from fault labels.
    """

    # Validate maximum number of tests.
    # bool must be rejected explicitly because bool is a subclass of int.
    if (
        isinstance(max_tests, bool)
        or not isinstance(max_tests, int)
        or not 1 <= max_tests <= 5
    ):
        raise ValueError(
            "max_tests must be an integer between 1 and 5."
        )

    if not isinstance(observations_by_test, dict):
        raise ValueError(
            "Observations must be a dictionary."
        )

    if not isinstance(initial_priors, dict):
        raise ValueError(
            "Initial priors must be a dictionary."
        )

    current_priors = initial_priors.copy()

    completed_tests = []
    history = []

    for step in range(1, max_tests + 1):

        # Select the most informative remaining diagnostic test.
        selection = select_next_test(
            current_priors=current_priors,
            completed_tests=completed_tests
        )

        if selection["status"] == "all_tests_completed":
            break

        selected = selection["selected_test"]
        test_id = selected["test_id"]

        # Retrieve the externally supplied observation.
        if test_id not in observations_by_test:
            raise ValueError(
                f"Missing observation for selected test: {test_id}"
            )

        observed_outcome = observations_by_test[test_id]

        # Apply Bayesian probability updating.
        update = update_fault_probabilities(
            current_priors=current_priors,
            test_id=test_id,
            observed_outcome=observed_outcome
        )

        posterior = update["posterior_probabilities"]

        # Record the diagnostic step.
        history.append({
            "step": step,
            "selected_test": selected,
            "observed_outcome": observed_outcome,
            "prior_probabilities": current_priors.copy(),
            "posterior_probabilities": posterior.copy(),
            "evidence_probability": update["evidence_probability"]
        })

        # Update current fault hypotheses.
        current_priors = posterior

        # Prevent repeated diagnostic tests.
        completed_tests.append(test_id)

    return {
        "status": "completed",
        "tests_completed": len(completed_tests),
        "completed_test_ids": completed_tests,
        "final_fault_probabilities": current_priors,
        "diagnostic_history": history
    }


def main():

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    initial_priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    # Illustrative simulation inputs only.
    # These are not held-out experimental observations.
    observations = {
        "T1": "NORMAL",
        "T2": "NORMAL",
        "T3": "LOW",
        "T4": "HIGH",
        "T5": "HIGH"
    }

    result = run_adaptive_diagnosis(
        initial_priors=initial_priors,
        observations_by_test=observations,
        max_tests=5
    )

    print("\nROOTCAUSE AI")
    print("SPRINT 2.5 - SEQUENTIAL ADAPTIVE DIAGNOSIS")
    print("=" * 55)

    for record in result["diagnostic_history"]:

        print(f"\nSTEP {record['step']}")

        print(
            "Selected test:",
            record["selected_test"]["test_name"],
            f"({record['selected_test']['test_id']})"
        )

        print(
            "Observed outcome:",
            record["observed_outcome"]
        )

        print("Updated fault probabilities:")

        for fault, probability in (
            record["posterior_probabilities"].items()
        ):
            print(f"  {fault}: {probability:.4f}")

    print("\n" + "=" * 55)
    print("FINAL FAULT PROBABILITIES")

    for fault, probability in (
        result["final_fault_probabilities"].items()
    ):
        print(f"{fault}: {probability:.4f}")

    print("\nTests completed:", result["tests_completed"])

    print(
        "Test sequence:",
        " -> ".join(result["completed_test_ids"])
    )

    print("\nADAPTIVE DIAGNOSIS EXECUTION COMPLETED.")


if __name__ == "__main__":
    main()

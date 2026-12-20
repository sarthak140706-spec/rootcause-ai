
import json
import math
from pathlib import Path

from select_next_test import validate_priors


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

VALID_OUTCOMES = ["LOW", "NORMAL", "HIGH"]

TOLERANCE = 1e-9


def update_fault_probabilities(
    current_priors,
    test_id,
    observed_outcome
):
    """
    Update fault probabilities using Bayes' theorem.

    P(F | O,T) = P(O | F,T) * P(F) / P(O | T)
    """

    validate_priors(current_priors)

    if not isinstance(test_id, str):
        raise ValueError("Test ID must be a string.")

    if observed_outcome not in VALID_OUTCOMES:
        raise ValueError("Invalid diagnostic outcome.")

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    diagnostic_tests = probability_data["diagnostic_tests"]

    if test_id not in diagnostic_tests:
        raise ValueError(f"Unknown diagnostic test: {test_id}")

    test_data = diagnostic_tests[test_id]

    numerators = {}

    for fault in FAULTS:

        likelihood = test_data["outcomes"][fault][
            "probabilities"
        ][observed_outcome]

        numerators[fault] = (
            current_priors[fault] * likelihood
        )

    evidence_probability = sum(numerators.values())

    if evidence_probability <= 0:
        raise ValueError(
            "Observed outcome has zero probability."
        )

    posterior = {
        fault: numerators[fault] / evidence_probability
        for fault in FAULTS
    }

    if not math.isclose(
        sum(posterior.values()),
        1.0,
        abs_tol=TOLERANCE
    ):
        raise ArithmeticError(
            "Posterior probabilities failed normalization."
        )

    return {
        "test_id": test_id,
        "test_name": test_data["name"],
        "observed_outcome": observed_outcome,
        "evidence_probability": evidence_probability,
        "prior_probabilities": current_priors.copy(),
        "posterior_probabilities": posterior
    }


def main():

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    result = update_fault_probabilities(
        current_priors=priors,
        test_id="T5",
        observed_outcome="HIGH"
    )

    print("\nBAYESIAN FAULT PROBABILITY UPDATE")
    print("--------------------------------")

    print(
        f"Test: {result['test_name']} "
        f"({result['test_id']})"
    )

    print(f"Observed outcome: {result['observed_outcome']}")

    print(
        f"Evidence probability: "
        f"{result['evidence_probability']:.6f}"
    )

    print("\nUpdated fault probabilities:")

    for fault, probability in (
        result["posterior_probabilities"].items()
    ):
        print(f"{fault}: {probability:.6f} "
              f"({probability * 100:.2f}%)")


if __name__ == "__main__":
    main()

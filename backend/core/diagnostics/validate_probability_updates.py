
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DIAGNOSTICS_PATH = PROJECT_ROOT / "backend/core/diagnostics"

sys.path.insert(0, str(DIAGNOSTICS_PATH))

from update_fault_probabilities import update_fault_probabilities


FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

TOLERANCE = 1e-9


def independent_bayesian_update(priors, test_data, outcome):
    """Independent implementation for validation."""

    numerators = {}

    for fault in FAULTS:
        likelihood = (
            test_data["outcomes"][fault]["probabilities"][outcome]
        )

        numerators[fault] = priors[fault] * likelihood

    denominator = sum(numerators.values())

    if denominator <= 0:
        raise ValueError("Zero evidence probability.")

    return {
        fault: numerators[fault] / denominator
        for fault in FAULTS
    }


def assert_valid_distribution(probabilities):
    assert set(probabilities) == set(FAULTS)

    for probability in probabilities.values():
        assert isinstance(probability, (int, float))
        assert math.isfinite(probability)
        assert 0 <= probability <= 1

    assert math.isclose(
        sum(probabilities.values()),
        1.0,
        abs_tol=TOLERANCE
    )


def main():

    import json

    probability_path = (
        PROJECT_ROOT
        / "reports/sprint2/fault_outcome_probabilities.json"
    )

    with open(probability_path, encoding="utf-8") as file:
        probability_data = json.load(file)

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    diagnostic_tests = probability_data["diagnostic_tests"]

    print("\nSPRINT 2.5: BAYESIAN UPDATE VALIDATION")
    print("-------------------------------------")

    # Check 1: Independent mathematical verification
    print("\n[1/7] Checking independent Bayesian calculation...")

    result = update_fault_probabilities(
        priors, "T5", "HIGH"
    )

    expected = independent_bayesian_update(
        priors, diagnostic_tests["T5"], "HIGH"
    )

    for fault in FAULTS:
        assert math.isclose(
            result["posterior_probabilities"][fault],
            expected[fault],
            abs_tol=TOLERANCE
        )

    print("PASS: Posterior matches independent calculation.")

    # Check 2: Normalization
    print("\n[2/7] Checking posterior normalization...")

    assert_valid_distribution(
        result["posterior_probabilities"]
    )

    print("PASS: Posterior probabilities sum to 1.")

    # Check 3: All diagnostic outcomes
    print("\n[3/7] Checking all diagnostic outcomes...")

    for outcome in OUTCOMES:
        outcome_result = update_fault_probabilities(
            priors, "T5", outcome
        )

        assert_valid_distribution(
            outcome_result["posterior_probabilities"]
        )

    print("PASS: LOW, NORMAL and HIGH produce valid distributions.")

    # Check 4: Probability bounds
    print("\n[4/7] Checking probability bounds...")

    for test_id in diagnostic_tests:
        for outcome in OUTCOMES:
            outcome_result = update_fault_probabilities(
                priors, test_id, outcome
            )

            for probability in (
                outcome_result["posterior_probabilities"].values()
            ):
                assert 0 <= probability <= 1

    print("PASS: All posterior probabilities are within [0, 1].")

    # Check 5: Invalid test ID
    print("\n[5/7] Checking invalid test ID rejection...")

    try:
        update_fault_probabilities(priors, "T99", "HIGH")
        raise AssertionError("Invalid test ID was accepted.")
    except ValueError:
        print("PASS: Invalid test ID rejected.")

    # Check 6: Invalid outcome
    print("\n[6/7] Checking invalid outcome rejection...")

    try:
        update_fault_probabilities(priors, "T5", "UNKNOWN")
        raise AssertionError("Invalid outcome was accepted.")
    except ValueError:
        print("PASS: Invalid outcome rejected.")

    # Check 7: Zero-prior hypothesis
    print("\n[7/7] Checking zero-prior hypothesis handling...")

    zero_prior_case = {
        "TWF": 0.0,
        "HDF": 0.4,
        "PWF": 0.2,
        "OSF": 0.3,
        "RNF": 0.1
    }

    zero_result = update_fault_probabilities(
        zero_prior_case, "T5", "HIGH"
    )

    assert_valid_distribution(
        zero_result["posterior_probabilities"]
    )

    assert zero_result["posterior_probabilities"]["TWF"] == 0.0

    print("PASS: Zero-prior hypothesis remains at zero.")

    print("\nALL SEVEN VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

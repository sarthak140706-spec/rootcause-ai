
import json
import math
from pathlib import Path

from select_next_test import select_next_test


ROOT = Path(__file__).resolve().parents[3]

PROBABILITY_PATH = (
    ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

TOLERANCE = 1e-9


def independent_mutual_information(priors, test_data):

    result = 0.0

    for fault in FAULTS:
        for outcome in OUTCOMES:

            likelihood = (
                test_data["outcomes"][fault]["probabilities"][outcome]
            )

            joint = priors[fault] * likelihood

            marginal = sum(
                priors[f] *
                test_data["outcomes"][f]["probabilities"][outcome]
                for f in FAULTS
            )

            if joint > 0:
                result += joint * math.log2(
                    joint / (priors[fault] * marginal)
                )

    return result


def main():

    print("=" * 60)
    print("SPRINT 2.4 - ADAPTIVE SELECTOR VALIDATION")
    print("=" * 60)

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        data = json.load(file)

    original_priors = data["training_metadata"]["fault_priors"]
    tests = data["diagnostic_tests"]

    print("\n[1/6] Testing original priors...")

    original_result = select_next_test(original_priors)

    assert original_result["selected_test"]["test_id"] == "T5"

    print("PASS: Tool wear selected first.")

    print("\n[2/6] Testing updated fault priors...")

    updated_priors = {
        "TWF": 0.40,
        "HDF": 0.20,
        "PWF": 0.15,
        "OSF": 0.15,
        "RNF": 0.10
    }

    updated_result = select_next_test(updated_priors)

    assert updated_result["status"] == "test_selected"

    for item in updated_result["ranking"]:

        expected = independent_mutual_information(
            updated_priors,
            tests[item["test_id"]]
        )

        assert math.isclose(
            item["expected_information_gain_bits"],
            expected,
            abs_tol=TOLERANCE
        )

    print("PASS: Updated priors trigger recalculation.")
    print("Updated ranking:")

    for item in updated_result["ranking"]:
        print(
            f"  {item['test_id']} - {item['test_name']}: "
            f"{item['expected_information_gain_bits']:.6f} bits"
        )

    print("\n[3/6] Testing completed-test exclusion...")

    result = select_next_test(
        original_priors,
        completed_tests=["T5"]
    )

    assert result["selected_test"]["test_id"] != "T5"

    print("PASS: Previously completed test excluded.")

    print("\n[4/6] Testing exhausted tests...")

    result = select_next_test(
        original_priors,
        completed_tests=["T1", "T2", "T3", "T4", "T5"]
    )

    assert result["status"] == "all_tests_completed"
    assert result["selected_test"] is None

    print("PASS: Exhausted-test condition handled.")

    print("\n[5/6] Testing invalid test ID...")

    try:
        select_next_test(
            original_priors,
            completed_tests=["INVALID"]
        )
        raise AssertionError("Invalid test ID was accepted.")

    except ValueError:
        print("PASS: Invalid test ID rejected.")

    print("\n[6/6] Testing invalid probability distribution...")

    invalid_priors = {
        "TWF": 0.50,
        "HDF": 0.20,
        "PWF": 0.15,
        "OSF": 0.10,
        "RNF": 0.10
    }

    try:
        select_next_test(invalid_priors)
        raise AssertionError("Invalid priors were accepted.")

    except ValueError:
        print("PASS: Invalid probability distribution rejected.")

    print("\nALL SIX VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

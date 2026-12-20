
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

PROBABILITY_PATH = (
    ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

RESULT_PATH = (
    ROOT / "reports/sprint2/information_gain_results.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

TOLERANCE = 1e-9


def mutual_information(priors, test_data):
    """Independent calculation using the joint probability distribution."""

    total = 0.0

    for fault in FAULTS:
        for outcome in OUTCOMES:

            p_fault = priors[fault]

            p_outcome_given_fault = (
                test_data["outcomes"][fault]["probabilities"][outcome]
            )

            joint = p_fault * p_outcome_given_fault

            p_outcome = sum(
                priors[f] *
                test_data["outcomes"][f]["probabilities"][outcome]
                for f in FAULTS
            )

            if joint > 0:
                total += joint * math.log2(
                    joint / (p_fault * p_outcome)
                )

    return total


def main():

    print("=" * 60)
    print("SPRINT 2.3 - INDEPENDENT INFORMATION GAIN VALIDATION")
    print("=" * 60)

    with open(PROBABILITY_PATH, encoding="utf-8") as file:
        probability_data = json.load(file)

    with open(RESULT_PATH, encoding="utf-8") as file:
        result_data = json.load(file)

    priors = probability_data["training_metadata"]["fault_priors"]
    tests = probability_data["diagnostic_tests"]
    rankings = result_data["ranking"]

    print("\n[1/5] Checking input consistency...")

    assert set(priors) == set(FAULTS)
    assert len(tests) == 5
    assert len(rankings) == 5

    print("Five fault classes and five diagnostic tests verified.")

    print("\n[2/5] Independently calculating mutual information...")

    validation_results = []

    for item in rankings:

        test_id = item["test_id"]

        independent_eig = mutual_information(
            priors,
            tests[test_id]
        )

        original_eig = item["expected_information_gain_bits"]

        difference = abs(independent_eig - original_eig)

        validation_results.append({
            "test_id": test_id,
            "original_eig": original_eig,
            "independent_eig": independent_eig,
            "absolute_difference": difference
        })

        assert difference <= TOLERANCE, (
            f"Information gain mismatch for {test_id}"
        )

        assert independent_eig >= -TOLERANCE

    print("Independent calculations agree.")

    print("\n[3/5] Checking information gain bounds...")

    initial_entropy = result_data["initial_entropy_bits"]

    for item in validation_results:
        assert item["independent_eig"] <= initial_entropy + TOLERANCE

    print("All information gain values are within valid bounds.")

    print("\n[4/5] Checking ranking consistency...")

    independently_ranked = sorted(
        validation_results,
        key=lambda x: x["independent_eig"],
        reverse=True
    )

    original_order = [
        item["test_id"] for item in rankings
    ]

    independent_order = [
        item["test_id"] for item in independently_ranked
    ]

    assert original_order == independent_order

    print("Original and independently calculated rankings match.")

    print("\n[5/5] Final comparison...")

    for item in validation_results:
        print(
            f"{item['test_id']}: "
            f"Original={item['original_eig']:.9f}, "
            f"Independent={item['independent_eig']:.9f}, "
            f"Difference={item['absolute_difference']:.12f}"
        )

    print("\nMOST INFORMATIVE TEST:")
    print(result_data["most_informative_test"]["test_name"])

    print("\nALL INDEPENDENT VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

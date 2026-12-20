
import json
import math
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "sprint2"
    / "fault_outcome_probabilities.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "sprint2"
    / "information_gain_results.json"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

TOLERANCE = 1e-10


def entropy(probabilities):
    """Calculate Shannon entropy in bits."""
    return -sum(
        p * math.log2(p)
        for p in probabilities
        if p > 0
    )


def validate_distribution(probabilities, name):
    """Verify a probability distribution."""
    if any(p < 0 or p > 1 for p in probabilities):
        raise ValueError(f"Invalid probability in {name}")

    if not math.isclose(
        sum(probabilities),
        1.0,
        abs_tol=TOLERANCE
    ):
        raise ValueError(f"Probabilities do not sum to 1: {name}")


def calculate_information_gain(priors, diagnostic_tests):

    validate_distribution(
        [priors[f] for f in FAULTS],
        "Fault priors"
    )

    initial_entropy = entropy(
        [priors[f] for f in FAULTS]
    )

    results = []

    for test_id, test_data in diagnostic_tests.items():

        conditional = test_data["outcomes"]

        outcome_details = {}
        expected_posterior_entropy = 0.0

        for outcome in OUTCOMES:

            # P(outcome | test)
            marginal_probability = sum(
                priors[fault]
                * conditional[fault]["probabilities"][outcome]
                for fault in FAULTS
            )

            if marginal_probability <= 0:
                raise ValueError(
                    f"Zero probability for {test_id}, {outcome}"
                )

            # Bayesian posterior probabilities
            posterior = {}

            for fault in FAULTS:

                likelihood = conditional[fault]["probabilities"][outcome]

                posterior[fault] = (
                    priors[fault] * likelihood
                    / marginal_probability
                )

            posterior_values = [
                posterior[fault] for fault in FAULTS
            ]

            validate_distribution(
                posterior_values,
                f"{test_id} - {outcome} posterior"
            )

            posterior_entropy = entropy(posterior_values)

            expected_posterior_entropy += (
                marginal_probability * posterior_entropy
            )

            outcome_details[outcome] = {
                "marginal_probability": marginal_probability,
                "posterior_fault_probabilities": posterior,
                "posterior_entropy_bits": posterior_entropy
            }

        information_gain = (
            initial_entropy - expected_posterior_entropy
        )

        if information_gain < -TOLERANCE:
            raise ValueError(
                f"Negative information gain for {test_id}"
            )

        information_gain = max(0.0, information_gain)

        results.append({
            "test_id": test_id,
            "test_name": test_data["name"],
            "feature": test_data["feature"],
            "initial_entropy_bits": initial_entropy,
            "expected_posterior_entropy_bits":
                expected_posterior_entropy,
            "expected_information_gain_bits":
                information_gain,
            "outcomes": outcome_details
        })

    results.sort(
        key=lambda item: item["expected_information_gain_bits"],
        reverse=True
    )

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return initial_entropy, results


def main():

    print("=" * 60)
    print("ROOTCAUSE AI - SPRINT 2.3")
    print("ENTROPY AND EXPECTED INFORMATION GAIN")
    print("=" * 60)

    print("\n[1/4] Loading probability artifact...")

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    priors = data["training_metadata"]["fault_priors"]
    diagnostic_tests = data["diagnostic_tests"]

    if set(priors) != set(FAULTS):
        raise ValueError("Unexpected fault hypothesis classes")

    if len(diagnostic_tests) != 5:
        raise ValueError("Expected exactly five diagnostic tests")

    print("Probability artifact loaded.")

    print("\n[2/4] Calculating entropy and information gain...")

    initial_entropy, results = calculate_information_gain(
        priors,
        diagnostic_tests
    )

    print("\n[3/4] Validating results...")

    for result in results:

        eig = result["expected_information_gain_bits"]

        if eig > initial_entropy + TOLERANCE:
            raise ValueError("Information gain exceeds initial entropy")

        outcome_sum = sum(
            details["marginal_probability"]
            for details in result["outcomes"].values()
        )

        validate_distribution(
            [
                details["marginal_probability"]
                for details in result["outcomes"].values()
            ],
            f"{result['test_id']} outcome distribution"
        )

    output = {
        "experiment": "RootCause AI - Information Gain Diagnostics",
        "version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "methodology": {
            "entropy_measure": "Shannon entropy",
            "entropy_unit": "bits",
            "posterior_estimation": "Bayes theorem",
            "information_gain": "Initial entropy minus expected posterior entropy",
            "fault_prior_source": "fault_outcome_probabilities.json",
            "conditional_probability_source": "fault_outcome_probabilities.json",
            "held_out_test_data_used": False
        },
        "fault_hypotheses": FAULTS,
        "initial_entropy_bits": initial_entropy,
        "diagnostic_test_count": len(results),
        "ranking": results,
        "most_informative_test": {
            "test_id": results[0]["test_id"],
            "test_name": results[0]["test_name"],
            "expected_information_gain_bits":
                results[0]["expected_information_gain_bits"]
        }
    }

    print("\n[4/4] Saving information gain results...")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nINITIAL FAULT ENTROPY:")
    print(f"{initial_entropy:.6f} bits")

    print("\nDIAGNOSTIC TEST RANKING:")

    for result in results:
        print(
            f"Rank {result['rank']}: "
            f"{result['test_name']} "
            f"({result['expected_information_gain_bits']:.6f} bits)"
        )

    print("\nMOST INFORMATIVE TEST:")
    print(results[0]["test_name"])

    print("\nOUTPUT:")
    print(OUTPUT_PATH.relative_to(PROJECT_ROOT))

    print("\nSPRINT 2.3 CALCULATION COMPLETED.")


if __name__ == "__main__":
    main()

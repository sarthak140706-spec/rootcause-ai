
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/fault_outcome_probabilities.json"
)

with open(INPUT_PATH, encoding="utf-8") as file:
    data = json.load(file)

print("=" * 75)
print("SPRINT 2.2 — CONDITIONAL PROBABILITY AUDIT")
print("=" * 75)

for test_id, test in data["diagnostic_tests"].items():

    print(f"\n{test_id} - {test['name']}")

    for fault, details in test["outcomes"].items():

        probabilities = details["probabilities"]
        counts = details["counts"]

        formatted = {
            outcome: round(probability, 4)
            for outcome, probability in probabilities.items()
        }

        print(
            f"{fault:<5} "
            f"n={details['sample_count']:<3} "
            f"counts={counts} "
            f"probabilities={formatted}"
        )

print("\n" + "=" * 75)
print("PROBABILITY AUDIT COMPLETED")
print("=" * 75)


from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EVALUATION_DIR = (
    PROJECT_ROOT / "reports/sprint2/evaluation"
)

STEP_PATH = EVALUATION_DIR / "per_step_metrics.csv"
RECORD_PATH = EVALUATION_DIR / "per_record_results.csv"

CLASS_OUTPUT = (
    EVALUATION_DIR / "per_class_performance.csv"
)

CONFUSION_OUTPUT = (
    EVALUATION_DIR / "per_class_confusion_matrices.csv"
)

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

STRATEGIES = ["adaptive", "fixed_order", "random"]

BUDGETS = [1, 2, 3, 4, 5]

METRICS = ["precision", "recall", "f1-score"]


def calculate_report(actual, predicted):

    report = classification_report(
        actual,
        predicted,
        labels=FAULTS,
        output_dict=True,
        zero_division=0,
    )

    return report


def main():

    print("=" * 72)
    print("SPRINT 2.6 - PER-FAULT DIAGNOSTIC EVALUATION")
    print("=" * 72)

    step_df = pd.read_csv(STEP_PATH)
    record_df = pd.read_csv(RECORD_PATH)

    required_step_columns = {
        "UDI",
        "strategy",
        "replicate",
        "step",
        "predicted_fault",
    }

    required_record_columns = {
        "UDI",
        "actual_fault",
        "strategy",
        "replicate",
    }

    if not required_step_columns.issubset(step_df.columns):
        raise ValueError(
            "Per-step CSV is missing required columns."
        )

    if not required_record_columns.issubset(record_df.columns):
        raise ValueError(
            "Per-record CSV is missing required columns."
        )

    # Ground-truth mapping must be consistent across strategies.
    label_counts = (
        record_df.groupby("UDI")["actual_fault"]
        .nunique()
    )

    if not (label_counts == 1).all():
        raise ValueError(
            "A UDI has inconsistent ground-truth fault labels."
        )

    actual_mapping = (
        record_df[["UDI", "actual_fault"]]
        .drop_duplicates()
        .set_index("UDI")["actual_fault"]
    )

    if len(actual_mapping) != 65:
        raise ValueError(
            f"Expected 65 unique records, found {len(actual_mapping)}."
        )

    if not set(actual_mapping).issubset(set(FAULTS)):
        raise ValueError(
            "Unexpected ground-truth fault class found."
        )

    # Attach the actual fault to every diagnostic observation.
    evaluation = step_df.merge(
        actual_mapping.rename("actual_fault"),
        on="UDI",
        how="left",
        validate="many_to_one",
    )

    if evaluation["actual_fault"].isnull().any():
        raise ValueError(
            "Some diagnostic records have no ground-truth label."
        )

    if not set(evaluation["predicted_fault"]).issubset(set(FAULTS)):
        raise ValueError(
            "Unexpected predicted fault class found."
        )

    print("\nHeld-out record distribution:")

    distribution = (
        actual_mapping.value_counts()
        .reindex(FAULTS, fill_value=0)
    )

    print(distribution.to_string())

    print("\nEvaluating each diagnostic budget...")

    class_results = []
    confusion_results = []

    for budget in BUDGETS:

        print(f"\nProcessing budget: {budget} tests")

        budget_df = evaluation[
            evaluation["step"] == budget
        ].copy()

        for strategy in STRATEGIES:

            strategy_df = budget_df[
                budget_df["strategy"] == strategy
            ]

            if strategy != "random":

                if strategy_df["UDI"].nunique() != 65:
                    raise ValueError(
                        f"Incomplete {strategy} records at budget {budget}."
                    )

                reports = [
                    calculate_report(
                        strategy_df["actual_fault"].tolist(),
                        strategy_df["predicted_fault"].tolist(),
                    )
                ]

                confusion_matrices = [
                    confusion_matrix(
                        strategy_df["actual_fault"],
                        strategy_df["predicted_fault"],
                        labels=FAULTS,
                    )
                ]

            else:

                reports = []
                confusion_matrices = []

                replicate_ids = sorted(
                    strategy_df["replicate"].unique()
                )

                if len(replicate_ids) != 100:
                    raise ValueError(
                        f"Expected 100 random replicates, "
                        f"found {len(replicate_ids)}."
                    )

                for replicate in replicate_ids:

                    replicate_df = strategy_df[
                        strategy_df["replicate"] == replicate
                    ]

                    if replicate_df["UDI"].nunique() != 65:
                        raise ValueError(
                            f"Incomplete random replicate {replicate}."
                        )

                    reports.append(
                        calculate_report(
                            replicate_df["actual_fault"].tolist(),
                            replicate_df["predicted_fault"].tolist(),
                        )
                    )

                    confusion_matrices.append(
                        confusion_matrix(
                            replicate_df["actual_fault"],
                            replicate_df["predicted_fault"],
                            labels=FAULTS,
                        )
                    )

            # Aggregate per-class metrics.
            for fault in FAULTS:

                for metric in METRICS:

                    values = np.array([
                        report[fault][metric]
                        for report in reports
                    ])

                    class_results.append({
                        "budget": budget,
                        "strategy": strategy,
                        "fault": fault,
                        "metric": metric,
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=0)),
                        "replicates": len(values),
                        "support": int(distribution[fault]),
                    })

            # Average confusion matrix across strategy replicates.
            mean_matrix = np.mean(
                confusion_matrices,
                axis=0,
            )

            for actual_index, actual_fault in enumerate(FAULTS):

                for predicted_index, predicted_fault in enumerate(FAULTS):

                    confusion_results.append({
                        "budget": budget,
                        "strategy": strategy,
                        "actual_fault": actual_fault,
                        "predicted_fault": predicted_fault,
                        "mean_count": float(
                            mean_matrix[
                                actual_index,
                                predicted_index,
                            ]
                        ),
                        "replicates": len(confusion_matrices),
                    })

    class_df = pd.DataFrame(class_results)
    confusion_df = pd.DataFrame(confusion_results)

    class_df.to_csv(
        CLASS_OUTPUT,
        index=False,
    )

    confusion_df.to_csv(
        CONFUSION_OUTPUT,
        index=False,
    )

    # Display final-budget per-class F1.
    print("\n" + "=" * 72)
    print("PER-CLASS F1 AT FIVE TESTS")
    print("=" * 72)

    final_f1 = class_df[
        (class_df["budget"] == 5)
        & (class_df["metric"] == "f1-score")
    ]

    print(
        final_f1[
            [
                "strategy",
                "fault",
                "mean",
                "std",
                "support",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # Display adaptive per-class recall across budgets.
    print("\n" + "=" * 72)
    print("ADAPTIVE PER-CLASS RECALL BY TEST BUDGET")
    print("=" * 72)

    adaptive_recall = class_df[
        (class_df["strategy"] == "adaptive")
        & (class_df["metric"] == "recall")
    ]

    pivot = adaptive_recall.pivot(
        index="fault",
        columns="budget",
        values="mean",
    )

    print(
        pivot.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nOUTPUT FILES:")
    print(CLASS_OUTPUT)
    print(CONFUSION_OUTPUT)

    print("\nPER-FAULT EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()

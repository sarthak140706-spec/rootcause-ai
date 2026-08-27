import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)

from backend.core.history.config import (
    FAILURE_CLASSES,
)

from backend.core.rootcause.engine import (
    load_root_cause_engine,
)


def evaluate_root_cause_engine():

    print("=" * 75)
    print("ROOTCAUSE AI - ROOT CAUSE ENGINE EVALUATION")
    print("=" * 75)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    engine = (
        load_root_cause_engine()
    )

    failure_columns = list(
        FAILURE_CLASSES.keys()
    )

    df["failure_count_eval"] = (
        df[failure_columns]
        .sum(axis=1)
    )

    # For clean evaluation, use only
    # single-failure cases.
    evaluation_df = df[
        df[
            "failure_count_eval"
        ] == 1
    ].copy()

    print(
        f"\nEvaluating "
        f"{len(evaluation_df):,} "
        "single-failure incidents..."
    )

    y_true = []
    y_pred = []

    confidence_scores = []

    top3_correct = 0

    for _, row in (
        evaluation_df
        .iterrows()
    ):

        true_code = next(
            code
            for code
            in FAILURE_CLASSES
            if int(
                row[code]
            ) == 1
        )

        record = {
            feature:
                row[feature]
            for feature
            in NUMERIC_FEATURES
        }

        record[
            "Type"
        ] = row["Type"]

        record[
            "UDI"
        ] = int(
            row["UDI"]
        )

        result = (
            engine.investigate(
                record
            )
        )

        predicted_code = (
            result[
                "root_cause"
            ]["code"]
        )

        ranked_codes = [
            item[
                "code"
            ]
            for item
            in result[
                "rankings"
            ]
        ]

        y_true.append(
            true_code
        )

        y_pred.append(
            predicted_code
        )

        confidence_scores.append(
            result[
                "root_cause"
            ][
                "confidence"
            ]
        )

        if true_code in ranked_codes[:3]:

            top3_correct += 1

    accuracy = sum(
        true == pred
        for true, pred
        in zip(
            y_true,
            y_pred,
        )
    ) / len(y_true)

    top3_accuracy = (
        top3_correct
        / len(y_true)
    )

    average_confidence = (
        sum(
            confidence_scores
        )
        / len(
            confidence_scores
        )
    )

    labels = list(
        FAILURE_CLASSES.keys()
    )

    print("\nOverall Results")
    print("---------------")

    print(
        f"Top-1 Accuracy      : "
        f"{accuracy:.4f}"
    )

    print(
        f"Top-3 Accuracy      : "
        f"{top3_accuracy:.4f}"
    )

    print(
        f"Average Confidence  : "
        f"{average_confidence:.4f}"
    )

    print("\nConfusion Matrix")
    print("----------------")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    print(
        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        )
    )

    print("\nClassification Report")
    print("---------------------")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[
                FAILURE_CLASSES[
                    code
                ]
                for code in labels
            ],
            zero_division=0,
        )
    )

    # ---------------------------------------------------------
    # Show sample investigations
    # ---------------------------------------------------------

    print("\nSample Investigations")
    print("---------------------")

    for _, row in (
        evaluation_df
        .head(5)
        .iterrows()
    ):

        true_code = next(
            code
            for code
            in FAILURE_CLASSES
            if int(
                row[code]
            ) == 1
        )

        record = {
            feature:
                row[feature]
            for feature
            in NUMERIC_FEATURES
        }

        record["Type"] = (
            row["Type"]
        )

        record["UDI"] = int(
            row["UDI"]
        )

        result = (
            engine.investigate(
                record
            )
        )

        print(
            f"\nUDI "
            f"{int(row['UDI'])}"
        )

        print(
            f"Actual: "
            f"{FAILURE_CLASSES[true_code]}"
        )

        print(
            f"Predicted: "
            f"{result['root_cause']['name']}"
        )

        print(
            f"Confidence: "
            f"{result['root_cause']['confidence_percent']}%"
        )

        print(
            f"Diagnostic Status: "
            f"{result['diagnostic_status']}"
        )

        print(
            "Top Causes:"
        )

        for item in (
            result[
                "rankings"
            ][:3]
        ):

            print(
                f"  {item['code']} - "
                f"{item['name']}: "
                f"{item['confidence_percent']}%"
            )


if __name__ == "__main__":
    evaluate_root_cause_engine()
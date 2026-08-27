import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)

from backend.core.anomaly.detector import (
    load_detector,
)


def evaluate_detector():

    print("=" * 65)
    print("ROOTCAUSE AI - ANOMALY DETECTOR EVALUATION")
    print("=" * 65)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    detector = load_detector()

    y_true = []

    y_pred = []

    anomaly_scores = []

    print(
        f"\nEvaluating {len(df):,} records..."
    )

    for _, row in df.iterrows():

        record = {
            feature: row[feature]
            for feature in NUMERIC_FEATURES
        }

        record["Type"] = row[
            "Type"
        ]

        result = detector.detect(
            record
        )

        y_true.append(
            int(
                row["Machine failure"]
            )
        )

        y_pred.append(
            int(
                result["is_anomaly"]
            )
        )

        anomaly_scores.append(
            result["anomaly_score"]
        )

    print("\nConfusion Matrix")
    print("----------------")

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    print(matrix)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    print(
        f"\nPrecision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1 Score  : {f1:.4f}"
    )

    print("\nClassification Report")
    print("---------------------")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Normal",
                "Failure",
            ],
            zero_division=0,
        )
    )

    df["Detected anomaly"] = (
        y_pred
    )

    df["Anomaly score"] = (
        anomaly_scores
    )

    print("\nAverage anomaly scores")
    print("----------------------")

    print(
        df.groupby(
            "Machine failure"
        )["Anomaly score"]
        .mean()
    )


if __name__ == "__main__":
    evaluate_detector()
import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    METADATA_PATH,
)

from backend.core.anomaly.train import prepare_features


def tune_threshold():

    print("=" * 70)
    print("ROOTCAUSE AI - ANOMALY THRESHOLD TUNING")
    print("=" * 70)

    df = pd.read_csv(PROCESSED_DATA_PATH)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    X = prepare_features(df)
    X_scaled = scaler.transform(X)

    print("\nCalculating anomaly scores...")

    raw_scores = -model.score_samples(X_scaled)

    y_true = df["Machine failure"].astype(int).values

    # Use normal observations to establish candidate thresholds.
    normal_scores = raw_scores[y_true == 0]

    percentiles = [
        80,
        85,
        90,
        92,
        94,
        95,
        96,
        97,
        98,
        99,
    ]

    results = []

    print("\n" + "-" * 70)
    print(
        f"{'Percentile':<12}"
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
    )
    print("-" * 70)

    for percentile in percentiles:

        threshold = float(
            pd.Series(normal_scores).quantile(
                percentile / 100
            )
        )

        predictions = (
            raw_scores > threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        results.append(
            {
                "percentile": percentile,
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

        print(
            f"{percentile:<12}"
            f"{threshold:<12.6f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )

    # Select threshold with best F1 score.
    best = max(
        results,
        key=lambda x: x["f1"]
    )

    print("\n" + "=" * 70)
    print("BEST THRESHOLD")
    print("=" * 70)

    print(
        f"Percentile : {best['percentile']}"
    )

    print(
        f"Threshold  : {best['threshold']:.6f}"
    )

    print(
        f"Precision  : {best['precision']:.4f}"
    )

    print(
        f"Recall     : {best['recall']:.4f}"
    )

    print(
        f"F1 Score   : {best['f1']:.4f}"
    )

    predictions = (
        raw_scores > best["threshold"]
    ).astype(int)

    print("\nConfusion Matrix")
    print("----------------")

    print(
        confusion_matrix(
            y_true,
            predictions
        )
    )

    # Save selected threshold.
    metadata = joblib.load(
        METADATA_PATH
    )

    metadata[
        "original_threshold"
    ] = metadata["threshold"]

    metadata[
        "threshold"
    ] = best["threshold"]

    metadata[
        "threshold_percentile"
    ] = best["percentile"]

    metadata[
        "threshold_precision"
    ] = best["precision"]

    metadata[
        "threshold_recall"
    ] = best["recall"]

    metadata[
        "threshold_f1"
    ] = best["f1"]

    joblib.dump(
        metadata,
        METADATA_PATH
    )

    print(
        "\nBest threshold saved to metadata.joblib"
    )


if __name__ == "__main__":
    tune_threshold()
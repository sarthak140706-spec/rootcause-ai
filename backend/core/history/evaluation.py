import pandas as pd

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
)

from backend.core.history.config import (
    FAILURE_CLASSES,
    FEATURES,
)

from backend.core.history.similarity_engine import (
    load_historical_pattern_engine,
)


def evaluate_history_engine():

    print("=" * 75)
    print("ROOTCAUSE AI - HISTORICAL PATTERN ENGINE EVALUATION")
    print("=" * 75)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    engine = (
        load_historical_pattern_engine()
    )

    total = 0
    top1_correct = 0
    top3_correct = 0

    class_results = {}

    for code in FAILURE_CLASSES:

        class_results[code] = {
            "total": 0,
            "top1": 0,
            "top3": 0,
        }

    # Only evaluate records with exactly one
    # historical failure label.
    failure_columns = list(
        FAILURE_CLASSES.keys()
    )

    df[
        "evaluation_failure_count"
    ] = (
        df[failure_columns]
        .sum(axis=1)
    )

    evaluation_df = df[
        df[
            "evaluation_failure_count"
        ] == 1
    ].copy()

    print(
        f"\nEvaluating "
        f"{len(evaluation_df):,} "
        "single-failure historical incidents..."
    )

    for _, row in evaluation_df.iterrows():

        true_code = None

        for code in FAILURE_CLASSES:

            if int(
                row[code]
            ) == 1:

                true_code = code
                break

        if true_code is None:
            continue

        record = {
            feature: row[feature]
            for feature in FEATURES
        }

        result = engine.compare(
            record
        )

        ranked_codes = [
            item["code"]
            for item
            in result[
                "all_patterns"
            ]
        ]

        total += 1

        class_results[
            true_code
        ]["total"] += 1

        if (
            ranked_codes
            and ranked_codes[0]
            == true_code
        ):

            top1_correct += 1

            class_results[
                true_code
            ]["top1"] += 1

        if true_code in ranked_codes[:3]:

            top3_correct += 1

            class_results[
                true_code
            ]["top3"] += 1

    # ---------------------------------------------------------
    # Overall results
    # ---------------------------------------------------------

    top1_accuracy = (
        top1_correct / total
        if total
        else 0
    )

    top3_accuracy = (
        top3_correct / total
        if total
        else 0
    )

    print("\nOverall Results")
    print("---------------")

    print(
        f"Top-1 Accuracy : "
        f"{top1_accuracy:.4f}"
    )

    print(
        f"Top-3 Accuracy : "
        f"{top3_accuracy:.4f}"
    )

    # ---------------------------------------------------------
    # Per-class results
    # ---------------------------------------------------------

    print("\nPer Failure Class")
    print("-----------------")

    for code, name in FAILURE_CLASSES.items():

        result = class_results[
            code
        ]

        class_total = result[
            "total"
        ]

        if class_total == 0:
            continue

        top1 = (
            result["top1"]
            / class_total
        )

        top3 = (
            result["top3"]
            / class_total
        )

        print(
            f"\n{code} - {name}"
        )

        print(
            f"Cases : {class_total}"
        )

        print(
            f"Top-1 : {top1:.4f}"
        )

        print(
            f"Top-3 : {top3:.4f}"
        )

    # ---------------------------------------------------------
    # Demonstrate several incidents
    # ---------------------------------------------------------

    print(
        "\n\nSample Historical Pattern Rankings"
    )

    print(
        "----------------------------------"
    )

    samples = evaluation_df.head(
        5
    )

    for _, row in samples.iterrows():

        true_code = next(
            code
            for code in FAILURE_CLASSES
            if int(row[code]) == 1
        )

        record = {
            feature: row[feature]
            for feature in FEATURES
        }

        result = engine.compare(
            record
        )

        print(
            f"\nUDI {int(row['UDI'])}"
        )

        print(
            f"Actual failure: "
            f"{true_code} - "
            f"{FAILURE_CLASSES[true_code]}"
        )

        for rank, pattern in enumerate(
            result["all_patterns"],
            start=1,
        ):

            print(
                f"{rank}. "
                f"{pattern['code']} - "
                f"{pattern['name']}: "
                f"{pattern['similarity_percent']}%"
            )


if __name__ == "__main__":
    evaluate_history_engine()
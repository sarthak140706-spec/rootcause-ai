import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from backend.core.history.config import (
    PROCESSED_DATA_PATH,
    FAILURE_CLASSES,
    FEATURES,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20


def build_profiles(train_df, scaler):
    """
    Build failure centroids using TRAINING data only.
    """

    profiles = {}

    for code, name in FAILURE_CLASSES.items():

        subset = train_df[
            train_df[code] == 1
        ].copy()

        if subset.empty:
            continue

        X = scaler.transform(
            subset[FEATURES]
        )

        profiles[code] = {
            "name": name,
            "count": len(subset),
            "centroid": np.mean(
                X,
                axis=0
            ),
        }

    return profiles


def compare_record(
    row,
    scaler,
    profiles,
):
    """
    Rank historical failure profiles for one unseen record.
    """

    X = pd.DataFrame(
        [{
            feature: row[feature]
            for feature in FEATURES
        }]
    )

    vector = scaler.transform(
        X
    )[0]

    results = []

    for code, profile in profiles.items():

        distance = float(
            np.linalg.norm(
                vector
                - profile["centroid"]
            )
        )

        raw_similarity = (
            1.0
            / (1.0 + distance)
        )

        results.append(
            {
                "code": code,
                "raw_similarity":
                    raw_similarity,
            }
        )

    total = sum(
        item["raw_similarity"]
        for item in results
    )

    if total <= 0:
        total = 1.0

    for item in results:

        item["similarity"] = (
            item["raw_similarity"]
            / total
        )

    results.sort(
        key=lambda item:
        item["similarity"],
        reverse=True,
    )

    return results


def evaluate_holdout():

    print("=" * 75)
    print("ROOTCAUSE AI - HISTORICAL INTELLIGENCE HOLDOUT TEST")
    print("=" * 75)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    failure_columns = list(
        FAILURE_CLASSES.keys()
    )

    df["failure_count"] = (
        df[failure_columns]
        .sum(axis=1)
    )

    # Evaluate only incidents having exactly
    # one known historical failure mode.
    incidents = df[
        df["failure_count"] == 1
    ].copy()

    def get_label(row):

        for code in failure_columns:

            if int(row[code]) == 1:
                return code

        return None

    incidents[
        "failure_class"
    ] = incidents.apply(
        get_label,
        axis=1,
    )

    print(
        f"\nAvailable single-failure incidents: "
        f"{len(incidents)}"
    )

    # ---------------------------------------------------------
    # Stratified train/test split
    # ---------------------------------------------------------

    train_df, test_df = train_test_split(
        incidents,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=incidents[
            "failure_class"
        ],
    )

    print(
        f"Training incidents: {len(train_df)}"
    )

    print(
        f"Unseen test incidents: {len(test_df)}"
    )

    # Important:
    # scaler is fitted only on training records.
    scaler = StandardScaler()

    scaler.fit(
        train_df[FEATURES]
    )

    profiles = build_profiles(
        train_df,
        scaler,
    )

    print("\nHistorical training profiles:")

    for code, profile in profiles.items():

        print(
            f"{code:<5}"
            f"{profile['name']:<40}"
            f"{profile['count']} cases"
        )

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    total = 0
    top1_correct = 0
    top3_correct = 0

    class_results = {
        code: {
            "total": 0,
            "top1": 0,
            "top3": 0,
        }
        for code in FAILURE_CLASSES
    }

    for _, row in test_df.iterrows():

        true_code = row[
            "failure_class"
        ]

        ranking = compare_record(
            row,
            scaler,
            profiles,
        )

        predicted_codes = [
            item["code"]
            for item in ranking
        ]

        total += 1

        class_results[
            true_code
        ]["total"] += 1

        if (
            predicted_codes
            and predicted_codes[0]
            == true_code
        ):

            top1_correct += 1

            class_results[
                true_code
            ]["top1"] += 1

        if true_code in predicted_codes[:3]:

            top3_correct += 1

            class_results[
                true_code
            ]["top3"] += 1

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

    print("\n" + "=" * 75)
    print("UNSEEN TEST RESULTS")
    print("=" * 75)

    print(
        f"Top-1 Accuracy : "
        f"{top1_accuracy:.4f}"
    )

    print(
        f"Top-3 Accuracy : "
        f"{top3_accuracy:.4f}"
    )

    print("\nPer Failure Class")
    print("-----------------")

    for code, name in FAILURE_CLASSES.items():

        results = class_results[
            code
        ]

        count = results[
            "total"
        ]

        if count == 0:
            continue

        top1 = (
            results["top1"]
            / count
        )

        top3 = (
            results["top3"]
            / count
        )

        print(
            f"\n{code} - {name}"
        )

        print(
            f"Test cases : {count}"
        )

        print(
            f"Top-1      : {top1:.4f}"
        )

        print(
            f"Top-3      : {top3:.4f}"
        )


if __name__ == "__main__":
    evaluate_holdout()
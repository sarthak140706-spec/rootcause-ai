import itertools
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from backend.core.anomaly.detector import load_detector
from backend.core.rootcause.rules import calculate_rule_scores
from backend.core.rootcause.config import ROOT_CAUSE_NAMES
from backend.core.history.config import FEATURES


DATA_PATH = "data/processed/ai4i_processed.csv"

FAILURE_COLUMNS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20


detector = load_detector()


def get_actual_failure(row):

    active = [
        code
        for code in FAILURE_COLUMNS
        if int(row[code]) == 1
    ]

    if len(active) == 1:
        return active[0]

    return None


# ============================================================
# Build historical model ONLY from calibration data
# ============================================================

def build_history_profiles(train_df):

    scaler = StandardScaler()

    scaler.fit(
        train_df[FEATURES]
    )

    profiles = {}

    for code in FAILURE_COLUMNS:

        subset = train_df[
            train_df[code] == 1
        ]

        if subset.empty:
            continue

        X = scaler.transform(
            subset[FEATURES]
        )

        profiles[code] = np.mean(
            X,
            axis=0,
        )

    return scaler, profiles


def historical_scores_for_record(
    record,
    scaler,
    profiles,
):

    row = pd.DataFrame(
        [{
            feature: float(record[feature])
            for feature in FEATURES
        }]
    )

    vector = scaler.transform(
        row
    )[0]

    raw_scores = {}

    for code, centroid in profiles.items():

        distance = float(
            np.linalg.norm(
                vector - centroid
            )
        )

        raw_scores[code] = (
            1.0
            / (1.0 + distance)
        )

    total = sum(
        raw_scores.values()
    )

    if total <= 0:
        total = 1.0

    return {
        code: score / total
        for code, score
        in raw_scores.items()
    }


# ============================================================
# Prepare intelligence
# ============================================================

def prepare_cases(
    df,
    history_scaler,
    history_profiles,
):

    cases = []

    for _, row in df.iterrows():

        actual = get_actual_failure(
            row
        )

        if actual is None:
            continue

        record = row.to_dict()

        anomaly = detector.detect(
            record
        )

        anomaly_score = float(
            np.clip(
                anomaly["anomaly_score"],
                0,
                1,
            )
        )

        historical = (
            historical_scores_for_record(
                record,
                history_scaler,
                history_profiles,
            )
        )

        rules = calculate_rule_scores(
            record
        )["scores"]

        cases.append(
            {
                "actual": actual,
                "historical": historical,
                "rules": rules,
                "anomaly": anomaly_score,
            }
        )

    return cases


# ============================================================
# Weight evaluation
# ============================================================

def evaluate_weights(
    cases,
    historical_weight,
    rule_weight,
    anomaly_weight,
):

    top1_correct = 0
    top3_correct = 0

    for case in cases:

        rankings = []

        for code in ROOT_CAUSE_NAMES:

            hist = case[
                "historical"
            ].get(
                code,
                0,
            )

            rule = case[
                "rules"
            ].get(
                code,
                0,
            )

            score = (
                historical_weight
                * hist
                +
                rule_weight
                * rule
                +
                anomaly_weight
                * case["anomaly"]
                * max(
                    hist,
                    rule,
                )
            )

            rankings.append(
                (
                    code,
                    score,
                )
            )

        rankings.sort(
            key=lambda item:
            item[1],
            reverse=True,
        )

        predicted = rankings[
            0
        ][0]

        top3 = [
            code
            for code, _
            in rankings[:3]
        ]

        if predicted == case[
            "actual"
        ]:
            top1_correct += 1

        if case["actual"] in top3:
            top3_correct += 1

    total = len(cases)

    return {
        "top1":
            top1_correct / total,

        "top3":
            top3_correct / total,
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print(
        "ROOTCAUSE AI - "
        "LEAKAGE-FREE FUSION CALIBRATION"
    )
    print("=" * 75)

    df = pd.read_csv(
        DATA_PATH
    )

    single_failure = (
        df[FAILURE_COLUMNS]
        .sum(axis=1)
        == 1
    )

    df = df[
        single_failure
    ].copy()

    df["failure_class"] = (
        df.apply(
            get_actual_failure,
            axis=1,
        )
    )

    calibration_df, holdout_df = (
        train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df[
                "failure_class"
            ],
        )
    )

    print(
        f"\nCalibration incidents : "
        f"{len(calibration_df)}"
    )

    print(
        f"Unseen holdout        : "
        f"{len(holdout_df)}"
    )

    # Historical intelligence is fitted
    # ONLY on calibration incidents.
    history_scaler, history_profiles = (
        build_history_profiles(
            calibration_df
        )
    )

    print(
        "\nHistorical profiles built "
        "from calibration data only."
    )

    print(
        "\nPreparing calibration intelligence..."
    )

    calibration_cases = (
        prepare_cases(
            calibration_df,
            history_scaler,
            history_profiles,
        )
    )

    print(
        "Preparing holdout intelligence..."
    )

    holdout_cases = (
        prepare_cases(
            holdout_df,
            history_scaler,
            history_profiles,
        )
    )

    weight_values = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ]

    results = []

    print(
        "\nSearching weight combinations..."
    )

    for hist_weight, rule_weight in (
        itertools.product(
            weight_values,
            repeat=2,
        )
    ):

        anomaly_weight = (
            1.0
            - hist_weight
            - rule_weight
        )

        if anomaly_weight < 0:
            continue

        anomaly_weight = round(
            anomaly_weight,
            10,
        )

        if (
            hist_weight == 0
            and rule_weight == 0
        ):
            continue

        metrics = evaluate_weights(
            calibration_cases,
            hist_weight,
            rule_weight,
            anomaly_weight,
        )

        results.append(
            {
                "historical":
                    hist_weight,
                "rules":
                    rule_weight,
                "anomaly":
                    anomaly_weight,
                "top1":
                    metrics["top1"],
                "top3":
                    metrics["top3"],
            }
        )

    results.sort(
        key=lambda item: (
            item["top1"],
            item["top3"],
        ),
        reverse=True,
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "TOP CALIBRATION RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        f"\n{'Hist':<10}"
        f"{'Rules':<10}"
        f"{'Anomaly':<10}"
        f"{'Top-1':<12}"
        f"{'Top-3':<12}"
    )

    print("-" * 54)

    for result in results[:10]:

        print(
            f"{result['historical']:<10.2f}"
            f"{result['rules']:<10.2f}"
            f"{result['anomaly']:<10.2f}"
            f"{result['top1']:<12.4f}"
            f"{result['top3']:<12.4f}"
        )

    best = results[0]

    holdout = evaluate_weights(
        holdout_cases,
        best["historical"],
        best["rules"],
        best["anomaly"],
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "SELECTED WEIGHTS"
    )

    print(
        "=" * 75
    )

    print(
        f"Historical : "
        f"{best['historical']:.2f}"
    )

    print(
        f"Rules      : "
        f"{best['rules']:.2f}"
    )

    print(
        f"Anomaly    : "
        f"{best['anomaly']:.2f}"
    )

    print(
        f"\nCalibration Top-1 : "
        f"{best['top1']:.4f}"
    )

    print(
        f"Calibration Top-3 : "
        f"{best['top3']:.4f}"
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "TRUE UNSEEN HOLDOUT RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        f"Holdout incidents : "
        f"{len(holdout_cases)}"
    )

    print(
        f"Top-1 Accuracy    : "
        f"{holdout['top1']:.4f}"
    )

    print(
        f"Top-3 Accuracy    : "
        f"{holdout['top3']:.4f}"
    )


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"
MANIFEST_PATH = PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
ARTIFACT_DIR = PROJECT_ROOT / "reports/baseline/artifacts"
OUTPUT_DIR = PROJECT_ROOT / "reports/baseline/evaluation"

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature difference [K]",
    "Power [kW]",
    "Tool wear torque interaction",
]

FAILURE_CLASSES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

TYPE_MAPPING = {"L": 0, "M": 1, "H": 2}


def prepare_anomaly_features(df):
    X = df[NUMERIC_FEATURES].copy()
    X["Type_encoded"] = df["Type"].map(TYPE_MAPPING)

    if X.isnull().any().any():
        raise ValueError("Missing or invalid anomaly features.")

    return X.astype(float)


def main():

    print("=" * 65)
    print("ROOTCAUSE AI — HELD-OUT BASELINE EVALUATION")
    print("=" * 65)

    # -----------------------------------------------------
    # 1. Load data, manifest and artifacts
    # -----------------------------------------------------

    df = pd.read_csv(DATA_PATH)
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    anomaly_model = joblib.load(
        ARTIFACT_DIR / "anomaly_model.joblib"
    )
    anomaly_scaler = joblib.load(
        ARTIFACT_DIR / "anomaly_scaler.joblib"
    )
    profiles = joblib.load(
        ARTIFACT_DIR / "failure_profiles.joblib"
    )
    history_scaler = joblib.load(
        ARTIFACT_DIR / "history_scaler.joblib"
    )
    metadata = json.loads(
        (ARTIFACT_DIR / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("Artifact and manifest dataset hashes differ.")

    indexed = df.set_index("UDI", drop=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # 2. Evaluate anomaly detection
    # -----------------------------------------------------

    print("\n[1/2] Evaluating anomaly detection...")

    anomaly_ids = manifest["anomaly_evaluation_udi"]

    normal_ids = anomaly_ids["normal_test"]
    failure_ids = anomaly_ids["machine_failure_positive_test"]

    if set(normal_ids) & set(failure_ids):
        raise ValueError("Anomaly evaluation cohorts overlap.")

    if set(normal_ids) & set(manifest["cohorts_udi"]["normal_train"]):
        raise ValueError("Normal test records overlap training records.")

    normal_test = indexed.loc[normal_ids].copy()
    failure_test = indexed.loc[failure_ids].copy()

    evaluation_df = pd.concat(
        [normal_test, failure_test]
    )

    y_true = np.concatenate([
        np.zeros(len(normal_test), dtype=int),
        np.ones(len(failure_test), dtype=int),
    ])

    X = prepare_anomaly_features(evaluation_df)

    X_scaled = anomaly_scaler.transform(X)

    anomaly_scores = -anomaly_model.score_samples(X_scaled)

    threshold = float(metadata["anomaly_threshold"])

    y_pred = (anomaly_scores >= threshold).astype(int)

    anomaly_metrics = {
        "normal_test_records": int(len(normal_test)),
        "failure_positive_records": int(len(failure_test)),
        "threshold": threshold,
        "threshold_source": "training_normal_99th_percentile",
        "roc_auc": float(roc_auc_score(y_true, anomaly_scores)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, anomaly_scores)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }

    print("\nANOMALY DETECTION RESULTS")
    print("-" * 45)

    for key, value in anomaly_metrics.items():
        print(f"{key}: {value}")

    # -----------------------------------------------------
    # 3. Evaluate root-cause classification
    # -----------------------------------------------------

    print("\n[2/2] Evaluating root-cause classification...")

    rca_test_ids = manifest["cohorts_udi"]["rca_test"]

    rca_train_ids = manifest["cohorts_udi"]["rca_train"]

    if set(rca_test_ids) & set(rca_train_ids):
        raise ValueError("RCA train/test overlap detected.")

    rca_test = indexed.loc[rca_test_ids].copy()

    y_true_rca = (
        rca_test[FAILURE_CLASSES]
        .idxmax(axis=1)
        .tolist()
    )

    X_rca = rca_test[NUMERIC_FEATURES].astype(float)

    X_rca_scaled = history_scaler.transform(X_rca)

    # Compare each test record with the five training-only
    # failure centroids.

    centroids = np.vstack([
        profiles[class_name]["centroid"]
        for class_name in FAILURE_CLASSES
    ])

    distances = np.linalg.norm(
        X_rca_scaled[:, np.newaxis, :] - centroids[np.newaxis, :, :],
        axis=2,
    )

    ranked_indices = np.argsort(distances, axis=1)

    predictions = [
        FAILURE_CLASSES[index]
        for index in ranked_indices[:, 0]
    ]

    top3_predictions = [
        [FAILURE_CLASSES[index] for index in row[:3]]
        for row in ranked_indices
    ]

    top3_correct = [
        actual in predicted
        for actual, predicted in zip(
            y_true_rca, top3_predictions
        )
    ]

    rca_metrics = {
        "test_records": int(len(rca_test)),
        "accuracy": float(
            accuracy_score(y_true_rca, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true_rca,
                predictions,
                labels=FAILURE_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_rca, predictions)
        ),
        "top3_accuracy": float(np.mean(top3_correct)),
        "classification_report": classification_report(
            y_true_rca,
            predictions,
            labels=FAILURE_CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }

    print("\nROOT-CAUSE CLASSIFICATION RESULTS")
    print("-" * 45)

    for key, value in rca_metrics.items():
        if key != "classification_report":
            print(f"{key}: {value}")

    print("\nPER-CLASS REPORT")
    print(
        classification_report(
            y_true_rca,
            predictions,
            labels=FAILURE_CLASSES,
            zero_division=0,
        )
    )

    # -----------------------------------------------------
    # 4. Save evaluation results
    # -----------------------------------------------------

    results = {
        "experiment": "rootcause_ai_baseline_v2",
        "dataset_sha256": metadata["dataset_sha256"],
        "anomaly_detection": anomaly_metrics,
        "root_cause_classification": rca_metrics,
        "evaluation_protocol": {
            "test_data_used_for_fitting": False,
            "anomaly_threshold_tuned_on_test": False,
            "rootcause_method": "nearest_training_failure_centroid",
        },
    }

    (OUTPUT_DIR / "baseline_metrics.json").write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    predictions_df = pd.DataFrame({
        "UDI": rca_test["UDI"].astype(int).tolist(),
        "actual": y_true_rca,
        "predicted": predictions,
        "top3": [" | ".join(row) for row in top3_predictions],
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "rca_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Results: {OUTPUT_DIR / 'baseline_metrics.json'}")
    print(f"Predictions: {OUTPUT_DIR / 'rca_predictions.csv'}")


if __name__ == "__main__":
    main()

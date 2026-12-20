
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "ai4i_processed.csv"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "reports" / "baseline" / "split_manifest_v2.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "baseline" / "artifacts"
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_STATE = 42
N_ESTIMATORS = 300
ANOMALY_PERCENTILE = 99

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

TYPE_MAPPING = {
    "L": 0,
    "M": 1,
    "H": 2,
}

FAILURE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


# ---------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_anomaly_features(df):
    features = df[NUMERIC_FEATURES].copy()

    features["Type_encoded"] = (
        df["Type"]
        .map(TYPE_MAPPING)
    )

    if features.isnull().any().any():
        raise ValueError("Missing or invalid anomaly feature values.")

    return features.astype(float)


def robust_statistics(df):
    statistics = {}

    for feature in NUMERIC_FEATURES:
        values = df[feature].astype(float)

        median = float(values.median())

        mad = float(
            np.median(np.abs(values - median))
        )

        if mad == 0:
            mad = 1e-9

        statistics[feature] = {
            "median": median,
            "mad": mad,
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

    return statistics


def verify_ids(df, ids, name):
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate UDI values in {name}.")

    available = set(df["UDI"].astype(int))

    missing = set(ids) - available

    if missing:
        raise ValueError(
            f"{name} contains unknown UDI values: "
            f"{list(missing)[:5]}"
        )


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("ROOTCAUSE AI — EXPERIMENTAL BASELINE BUILDER")
    print("=" * 65)

    # 1. Load dataset and manifest

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    df = pd.read_csv(DATA_PATH)

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    print("\n[1/7] Verifying dataset integrity...")

    actual_hash = sha256_file(DATA_PATH)

    if actual_hash != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset SHA-256 does not match the frozen manifest."
        )

    if len(df) != manifest["counts"]["total_rows"]:
        raise ValueError("Dataset row count mismatch.")

    print("Dataset hash verified.")

    # 2. Read frozen partitions

    print("\n[2/7] Loading frozen UDI partitions...")

    cohorts = manifest["cohorts_udi"]

    normal_train_ids = cohorts["normal_train"]
    normal_test_ids = cohorts["normal_test"]

    rca_train_ids = cohorts["rca_train"]
    rca_test_ids = cohorts["rca_test"]

    verify_ids(df, normal_train_ids, "normal_train")
    verify_ids(df, normal_test_ids, "normal_test")
    verify_ids(df, rca_train_ids, "rca_train")
    verify_ids(df, rca_test_ids, "rca_test")

    # Ensure train/test partitions do not overlap.

    if set(normal_train_ids) & set(normal_test_ids):
        raise ValueError("Normal train/test overlap detected.")

    if set(rca_train_ids) & set(rca_test_ids):
        raise ValueError("RCA train/test overlap detected.")

    if set(normal_train_ids) & set(rca_test_ids):
        raise ValueError("Normal training overlaps RCA testing.")

    if set(rca_train_ids) & set(normal_test_ids):
        raise ValueError("RCA training overlaps normal testing.")

    indexed = df.set_index("UDI", drop=False)

    normal_train = indexed.loc[normal_train_ids].copy()
    normal_test = indexed.loc[normal_test_ids].copy()

    rca_train = indexed.loc[rca_train_ids].copy()
    rca_test = indexed.loc[rca_test_ids].copy()

    if not (normal_train["Machine failure"] == 0).all():
        raise ValueError("Anomaly training contains non-normal records.")

    if not (rca_train[FAILURE_COLUMNS].sum(axis=1) == 1).all():
        raise ValueError("RCA training contains invalid failure labels.")

    if not (rca_test[FAILURE_COLUMNS].sum(axis=1) == 1).all():
        raise ValueError("RCA testing contains invalid failure labels.")

    print(f"Normal training records: {len(normal_train)}")
    print(f"Normal testing records : {len(normal_test)}")
    print(f"RCA training records   : {len(rca_train)}")
    print(f"RCA testing records    : {len(rca_test)}")

    # 3. Train anomaly detector

    print("\n[3/7] Training Isolation Forest...")

    X_normal = prepare_anomaly_features(normal_train)

    anomaly_scaler = StandardScaler()

    X_normal_scaled = anomaly_scaler.fit_transform(X_normal)

    anomaly_model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    anomaly_model.fit(X_normal_scaled)

    normal_scores = -anomaly_model.score_samples(
        X_normal_scaled
    )

    anomaly_threshold = float(
        np.percentile(
            normal_scores,
            ANOMALY_PERCENTILE
        )
    )

    normal_stats = robust_statistics(normal_train)

    print(f"Anomaly threshold: {anomaly_threshold:.6f}")

    # 4. Build failure profiles

    print("\n[4/7] Building training-only failure profiles...")

    history_scaler = StandardScaler()

    X_rca = rca_train[NUMERIC_FEATURES].astype(float)

    X_rca_scaled = history_scaler.fit_transform(X_rca)

    rca_labels = (
        rca_train[FAILURE_COLUMNS]
        .idxmax(axis=1)
    )

    failure_profiles = {}

    for failure_class in FAILURE_COLUMNS:

        class_mask = (
            rca_labels == failure_class
        ).to_numpy()

        class_vectors = X_rca_scaled[class_mask]

        if len(class_vectors) == 0:
            raise ValueError(
                f"No training samples for {failure_class}."
            )

        failure_profiles[failure_class] = {
            "centroid": class_vectors.mean(axis=0),
            "sample_count": int(len(class_vectors)),
            "description": failure_class,
        }

    print("Created profiles for all five failure classes.")

    # 5. Build historical nearest-neighbour index

    print("\n[5/7] Building historical similarity index...")

    history_index = NearestNeighbors(
        n_neighbors=min(5, len(X_rca_scaled)),
        metric="euclidean",
        algorithm="auto",
    )

    history_index.fit(X_rca_scaled)

    history_reference = {
        "udi": rca_train["UDI"].astype(int).tolist(),
        "failure_class": rca_labels.tolist(),
    }

    # 6. Save experimental artifacts separately

    print("\n[6/7] Saving experimental artifacts...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifacts = {
        "anomaly_model.joblib": anomaly_model,
        "anomaly_scaler.joblib": anomaly_scaler,
        "normal_statistics.joblib": normal_stats,
        "failure_profiles.joblib": failure_profiles,
        "history_scaler.joblib": history_scaler,
        "history_index.joblib": history_index,
        "history_reference.joblib": history_reference,
    }

    for filename, artifact in artifacts.items():
        joblib.dump(
            artifact,
            OUTPUT_DIR / filename
        )

    metadata = {
        "experiment": "rootcause_ai_baseline_v2",
        "dataset": DATA_PATH.name,
        "dataset_sha256": actual_hash,
        "manifest_version": manifest["manifest_version"],
        "random_state": RANDOM_STATE,
        "anomaly_model": "IsolationForest",
        "n_estimators": N_ESTIMATORS,
        "anomaly_threshold": anomaly_threshold,
        "threshold_percentile": ANOMALY_PERCENTILE,
        "anomaly_feature_count": len(NUMERIC_FEATURES) + 1,
        "historical_feature_count": len(NUMERIC_FEATURES),
        "normal_training_records": len(normal_train),
        "normal_testing_records": len(normal_test),
        "rca_training_records": len(rca_train),
        "rca_testing_records": len(rca_test),
        "failure_class_distribution": {
            str(k): int(v)
            for k, v in rca_labels.value_counts().items()
        },
        "training_only_fitting": True,
        "test_data_used_for_fitting": False,
    }

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    # 7. Final report

    print("\n[7/7] Verifying saved artifacts...")

    for filename in artifacts:
        path = OUTPUT_DIR / filename

        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Artifact missing or empty: {filename}"
            )

    print("\n" + "=" * 65)
    print("EXPERIMENTAL BASELINE ARTIFACTS CREATED")
    print("=" * 65)

    for filename in list(artifacts) + ["metadata.json"]:
        print(f"[OK] {filename}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nProduction models were not modified.")
    print("Test partitions were not used for model fitting.")


if __name__ == "__main__":
    main()

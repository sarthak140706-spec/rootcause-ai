import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    STATS_PATH,
    METADATA_PATH,
    NUMERIC_FEATURES,
)


RANDOM_STATE = 42


def robust_statistics(df: pd.DataFrame):
    """
    Calculate robust baseline statistics using median and MAD.

    MAD = Median Absolute Deviation.

    These statistics will later help identify which individual
    operating parameter is behaving abnormally.
    """

    statistics = {}

    for feature in NUMERIC_FEATURES:

        values = df[feature].astype(float)

        median = float(values.median())

        mad = float(
            np.median(
                np.abs(values - median)
            )
        )

        # Prevent division by zero.
        if mad == 0:
            mad = 1e-9

        statistics[feature] = {
            "median": median,
            "mad": mad,
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

    return statistics


def prepare_features(df: pd.DataFrame):
    """
    Prepare numerical + encoded categorical features.
    """

    features = df[NUMERIC_FEATURES].copy()

    # Product quality/type:
    #
    # L -> 0
    # M -> 1
    # H -> 2

    type_mapping = {
        "L": 0,
        "M": 1,
        "H": 2,
    }

    features["Type_encoded"] = (
        df["Type"]
        .map(type_mapping)
        .fillna(1)
        .astype(int)
    )

    return features


def train_anomaly_detector():

    print("=" * 65)
    print("ROOTCAUSE AI - ANOMALY DETECTION TRAINING")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Load processed dataset
    # ---------------------------------------------------------

    print("\n[1/5] Loading processed dataset...")

    df = pd.read_csv(PROCESSED_DATA_PATH)

    print(
        f"Loaded {len(df):,} records."
    )

    # ---------------------------------------------------------
    # 2. Select known normal operating observations
    # ---------------------------------------------------------

    print("\n[2/5] Building normal operating baseline...")

    normal_df = df[
        df["Machine failure"] == 0
    ].copy()

    print(
        f"Normal records available: {len(normal_df):,}"
    )

    # ---------------------------------------------------------
    # 3. Prepare features
    # ---------------------------------------------------------

    print("\n[3/5] Preparing features...")

    X_normal = prepare_features(normal_df)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_normal)

    # ---------------------------------------------------------
    # 4. Train Isolation Forest
    # ---------------------------------------------------------

    print("\n[4/5] Training Isolation Forest...")

    model = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_scaled)

    # IsolationForest:
    #
    # Higher score_samples -> more normal
    # Lower score_samples  -> more abnormal
    #
    # Convert to anomaly magnitude.

    normal_raw_scores = (
        -model.score_samples(X_scaled)
    )

    # Use the 99th percentile of known-normal behaviour
    # as the anomaly threshold.

    threshold = float(
        np.percentile(
            normal_raw_scores,
            99
        )
    )

    min_score = float(
        normal_raw_scores.min()
    )

    max_score = float(
        normal_raw_scores.max()
    )

    statistics = robust_statistics(
        normal_df
    )

    # ---------------------------------------------------------
    # 5. Save artifacts
    # ---------------------------------------------------------

    print("\n[5/5] Saving model artifacts...")

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    joblib.dump(
        statistics,
        STATS_PATH
    )

    metadata = {
        "threshold": threshold,
        "normal_score_min": min_score,
        "normal_score_max": max_score,
        "numeric_features": NUMERIC_FEATURES,
        "training_records": len(normal_df),
        "random_state": RANDOM_STATE,
    }

    joblib.dump(
        metadata,
        METADATA_PATH
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(
        f"Training records : {len(normal_df):,}"
    )

    print(
        f"Features         : {X_normal.shape[1]}"
    )

    print(
        f"Anomaly threshold: {threshold:.6f}"
    )

    print(
        f"\nModel saved to:\n{MODEL_PATH}"
    )


if __name__ == "__main__":
    train_anomaly_detector()
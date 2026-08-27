import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from backend.core.history.config import (
    PROCESSED_DATA_PATH,
    PROFILE_PATH,
    SCALER_PATH,
    FAILURE_CLASSES,
    FEATURES,
)


def build_failure_profiles():

    print("=" * 70)
    print("ROOTCAUSE AI - HISTORICAL FAILURE PROFILE BUILDER")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load data
    # ---------------------------------------------------------

    print("\n[1/4] Loading processed dataset...")

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    print(
        f"Loaded {len(df):,} records."
    )

    # ---------------------------------------------------------
    # 2. Fit scaler
    # ---------------------------------------------------------

    print("\n[2/4] Building feature space...")

    scaler = StandardScaler()

    scaler.fit(
        df[FEATURES]
    )

    # ---------------------------------------------------------
    # 3. Build class profiles
    # ---------------------------------------------------------

    print("\n[3/4] Building historical failure profiles...")

    profiles = {}

    for code, name in FAILURE_CLASSES.items():

        subset = df[
            df[code] == 1
        ].copy()

        if subset.empty:
            continue

        X = scaler.transform(
            subset[FEATURES]
        )

        centroid = np.mean(
            X,
            axis=0
        )

        std_vector = np.std(
            X,
            axis=0
        )

        # Avoid zero standard deviations.
        std_vector = np.where(
            std_vector == 0,
            1e-9,
            std_vector
        )

        feature_means = {
            feature: float(
                subset[feature].mean()
            )
            for feature in FEATURES
        }

        feature_medians = {
            feature: float(
                subset[feature].median()
            )
            for feature in FEATURES
        }

        profiles[code] = {
            "code": code,
            "name": name,
            "count": int(
                len(subset)
            ),
            "centroid": centroid,
            "std_vector": std_vector,
            "feature_means":
                feature_means,
            "feature_medians":
                feature_medians,
        }

        print(
            f"{code:<5} "
            f"{name:<40} "
            f"{len(subset):>4} records"
        )

    # ---------------------------------------------------------
    # 4. Save
    # ---------------------------------------------------------

    print("\n[4/4] Saving historical intelligence artifacts...")

    PROFILE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        profiles,
        PROFILE_PATH
    )

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    print("\n" + "=" * 70)
    print("HISTORICAL PROFILES BUILT SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Failure classes: {len(profiles)}"
    )

    print(
        f"Profiles saved to:\n{PROFILE_PATH}"
    )


if __name__ == "__main__":
    build_failure_profiles()
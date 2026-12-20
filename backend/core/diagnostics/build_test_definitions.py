
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"

MANIFEST_PATH = (
    PROJECT_ROOT
    / "reports/baseline/split_manifest_v2.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports/sprint2"
OUTPUT_PATH = OUTPUT_DIR / "diagnostic_test_definitions.json"


# --------------------------------------------------
# RESEARCH CONFIGURATION
# --------------------------------------------------

LOWER_QUANTILE = 0.10
UPPER_QUANTILE = 0.90

DIAGNOSTIC_TESTS = {
    "T1": {
        "name": "Air temperature",
        "feature": "Air temperature [K]",
        "unit": "K"
    },
    "T2": {
        "name": "Process temperature",
        "feature": "Process temperature [K]",
        "unit": "K"
    },
    "T3": {
        "name": "Rotational speed",
        "feature": "Rotational speed [rpm]",
        "unit": "rpm"
    },
    "T4": {
        "name": "Torque",
        "feature": "Torque [Nm]",
        "unit": "Nm"
    },
    "T5": {
        "name": "Tool wear",
        "feature": "Tool wear [min]",
        "unit": "min"
    }
}


# --------------------------------------------------
# UTILITY FUNCTIONS
# --------------------------------------------------

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def classify_outcome(value, lower, upper):

    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 65)
    print("ROOTCAUSE AI — SPRINT 2.1")
    print("DIAGNOSTIC TEST DEFINITIONS")
    print("=" * 65)

    # 1. Verify required files

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    # 2. Verify dataset integrity

    print("\n[1/6] Verifying dataset integrity...")

    dataset_hash = calculate_sha256(DATA_PATH)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    if dataset_hash != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset hash does not match baseline manifest."
        )

    print("Dataset hash verified.")

    # 3. Load frozen normal training partition

    print("\n[2/6] Loading normal training partition...")

    df = pd.read_csv(DATA_PATH)

    normal_train_ids = manifest["cohorts_udi"]["normal_train"]

    normal_train = df.loc[
        df["UDI"].isin(normal_train_ids)
    ].copy()

    if len(normal_train) != len(normal_train_ids):
        raise ValueError(
            "Normal training partition size mismatch."
        )

    if normal_train["Machine failure"].sum() != 0:
        raise ValueError(
            "Training partition contains aggregate failure records."
        )

    print("Normal training records:", len(normal_train))

    # 4. Calculate quantile boundaries

    print("\n[3/6] Calculating quantile boundaries...")

    definitions = {}

    for test_id, config in DIAGNOSTIC_TESTS.items():

        feature = config["feature"]

        values = pd.to_numeric(
            normal_train[feature],
            errors="coerce"
        ).dropna()

        if values.empty:
            raise ValueError(
                f"No valid training values for {feature}"
            )

        lower = float(
            values.quantile(LOWER_QUANTILE)
        )

        upper = float(
            values.quantile(UPPER_QUANTILE)
        )

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError(
                f"Invalid boundaries for {feature}"
            )

        if lower >= upper:
            raise ValueError(
                f"Invalid quantile ordering for {feature}"
            )

        definitions[test_id] = {
            "name": config["name"],
            "feature": feature,
            "unit": config["unit"],
            "outcomes": [
                "LOW",
                "NORMAL",
                "HIGH"
            ],
            "lower_boundary": lower,
            "upper_boundary": upper,
            "lower_quantile": LOWER_QUANTILE,
            "upper_quantile": UPPER_QUANTILE,
            "training_count": int(len(values))
        }

    # 5. Save experiment definitions

    print("\n[4/6] Preparing experiment metadata...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = {
        "experiment": "Sprint 2.1 - Diagnostic Test Definitions",
        "version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_sha256": dataset_hash,

        "baseline_manifest_version": (
            manifest["manifest_version"]
        ),

        "methodology": {
            "threshold_method": "normal_training_quantile_binning",
            "lower_quantile": LOWER_QUANTILE,
            "upper_quantile": UPPER_QUANTILE,
            "training_cohort": "normal_train",
            "outcomes": [
                "LOW",
                "NORMAL",
                "HIGH"
            ],
            "failure_hypotheses": [
                "TWF",
                "HDF",
                "PWF",
                "OSF",
                "RNF"
            ],
            "engineered_features_included": False,
            "test_data_used_for_threshold_fitting": False
        },

        "training_records": len(normal_train),

        "diagnostic_test_count": len(definitions),

        "diagnostic_tests": definitions
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            artifact,
            file,
            indent=4
        )

    # 6. Verify saved artifact

    print("\n[5/6] Verifying saved definitions...")

    with open(
        OUTPUT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        saved = json.load(file)

    if len(saved["diagnostic_tests"]) != 5:
        raise ValueError(
            "Expected exactly five diagnostic tests."
        )

    if saved["training_records"] != 7714:
        raise ValueError(
            "Unexpected normal training record count."
        )

    if saved["methodology"][
        "test_data_used_for_threshold_fitting"
    ]:
        raise ValueError(
            "Test data must not be used for threshold fitting."
        )

    print("All five diagnostic tests verified.")

    # 7. Display boundaries

    print("\n[6/6] Diagnostic test definitions")
    print("-" * 65)

    for test_id, definition in saved[
        "diagnostic_tests"
    ].items():

        print(f"\n{test_id}: {definition['name']}")

        print(
            f"  Lower boundary: "
            f"{definition['lower_boundary']:.6f}"
            f" {definition['unit']}"
        )

        print(
            f"  Upper boundary: "
            f"{definition['upper_boundary']:.6f}"
            f" {definition['unit']}"
        )

        print("  Outcomes: LOW / NORMAL / HIGH")

    print("\n" + "=" * 65)
    print("SPRINT 2.1 DEFINITIONS CREATED SUCCESSFULLY")
    print("=" * 65)

    print("\nOutput:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

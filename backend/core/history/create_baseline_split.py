
import json
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "ai4i_processed.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "reports" / "baseline" / "split_manifest.json"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

FAILURE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = ["UDI"] + FAILURE_COLUMNS
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Select records with exactly one failure label.
    failure_sum = df[FAILURE_COLUMNS].sum(axis=1)
    eligible = df.loc[failure_sum == 1].copy()

    eligible["ground_truth"] = (
        eligible[FAILURE_COLUMNS]
        .idxmax(axis=1)
    )

    train_df, test_df = train_test_split(
        eligible,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=eligible["ground_truth"],
    )

    train_ids = sorted(train_df["UDI"].astype(int).tolist())
    test_ids = sorted(test_df["UDI"].astype(int).tolist())

    overlap = set(train_ids) & set(test_ids)

    if overlap:
        raise RuntimeError("Train/test leakage detected!")

    def distribution(frame):
        return {
            str(k): int(v)
            for k, v in frame["ground_truth"]
            .value_counts()
            .sort_index()
            .items()
        }

    dataset_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    manifest = {
        "experiment": "rootcause_baseline_v1",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "dataset": str(DATA_PATH.name),
        "dataset_sha256": dataset_hash,
        "eligible_records": len(eligible),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "train_test_overlap": len(overlap),
        "training_udi": train_ids,
        "testing_udi": test_ids,
        "training_distribution": distribution(train_df),
        "testing_distribution": distribution(test_df),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("\nBASELINE SPLIT CREATED")
    print("----------------------")
    print(f"Dataset rows: {len(df)}")
    print(f"Eligible records: {len(eligible)}")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Train/test overlap: {len(overlap)}")
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

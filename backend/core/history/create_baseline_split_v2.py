"""Create the complete Sprint 1 baseline split manifest (version 2).

This manifest separates:
- clean normal records for one-class anomaly-detector training/testing;
- single-failure records for five-class root-cause training/testing;
- multi-failure and unlabeled aggregate failures as challenge cohorts;
- label-inconsistent records for explicit audit, not silent relabeling.

No models are trained and no production artifacts are modified.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.core.history.config import PROCESSED_DATA_PATH, FAILURE_CLASSES

RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTPUT_PATH = (
    Path(__file__).resolve().parents[3]
    / "reports"
    / "baseline"
    / "split_manifest_v2.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_labels(frame: pd.DataFrame, failure_columns: list[str]) -> pd.Series:
    """Return the sole active failure-mode label for each single-failure row."""
    active = frame[failure_columns].astype(int)
    return active.idxmax(axis=1)


def ids(frame: pd.DataFrame) -> list[int]:
    return sorted(int(value) for value in frame["UDI"].tolist())


def distribution(frame: pd.DataFrame, column: str) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in frame[column].value_counts().sort_index().items()
    }


def main() -> None:
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {PROCESSED_DATA_PATH}")

    df = pd.read_csv(PROCESSED_DATA_PATH)
    failure_columns = list(FAILURE_CLASSES.keys())
    required = {"UDI", "Type", "Machine failure", *failure_columns}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df["UDI"].isna().any() or df["UDI"].duplicated().any():
        raise ValueError("UDI must be complete and unique.")

    failure_count = df[failure_columns].fillna(0).astype(int).sum(axis=1)
    machine_failure = df["Machine failure"].astype(int).eq(1)

    # Anomaly-detection cohorts use the aggregate Machine failure label.
    clean_normal = df.loc[(~machine_failure) & failure_count.eq(0)].copy()
    aggregate_failures = df.loc[machine_failure].copy()

    # Root-cause cohorts use the explicit failure-mode columns.
    single_failure = df.loc[failure_count.eq(1)].copy()
    single_failure["failure_class"] = class_labels(single_failure, failure_columns)
    multi_failure = df.loc[machine_failure & failure_count.gt(1)].copy()
    unlabeled_aggregate_failure = df.loc[machine_failure & failure_count.eq(0)].copy()

    # Label mismatch: aggregate Machine failure flag disagrees with whether
    # any explicit failure-mode flag is active.
    mismatch = df.loc[machine_failure.ne(failure_count.gt(0))].copy()

    # Split clean normal data by product Type, preserving its proportions.
    normal_train, normal_test = train_test_split(
        clean_normal,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=clean_normal["Type"],
    )

    # Split all singly-labelled fault modes, including RNF-labelled rows.
    # The Machine failure/RNF inconsistency is recorded separately below.
    class_counts = single_failure["failure_class"].value_counts()
    if len(class_counts) != len(failure_columns) or class_counts.min() < 2:
        raise ValueError(
            "Every failure class needs at least two single-label records; "
            f"observed counts: {class_counts.to_dict()}"
        )
    rca_train, rca_test = train_test_split(
        single_failure,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=single_failure["failure_class"],
    )

    cohorts = {
        "normal_train": ids(normal_train),
        "normal_test": ids(normal_test),
        "rca_train": ids(rca_train),
        "rca_test": ids(rca_test),
        "multi_failure_challenge": ids(multi_failure),
        "unlabeled_failure_challenge": ids(unlabeled_aggregate_failure),
        "label_mismatch_audit": ids(mismatch),
    }

    # The normal and RCA partitions must each be internally disjoint.
    if set(cohorts["normal_train"]) & set(cohorts["normal_test"]):
        raise RuntimeError("Normal train/test overlap detected.")
    if set(cohorts["rca_train"]) & set(cohorts["rca_test"]):
        raise RuntimeError("RCA train/test overlap detected.")

    # The mismatch list is an audit annotation and intentionally overlaps
    # the relevant RCA/challenge cohorts. It is not a separate partition.
    fit_ids = set(cohorts["normal_train"]) | set(cohorts["rca_train"])
    heldout_ids = (
        set(cohorts["normal_test"])
        | set(cohorts["rca_test"])
        | set(cohorts["multi_failure_challenge"])
        | set(cohorts["unlabeled_failure_challenge"])
    )
    if fit_ids.intersection(heldout_ids):
        raise RuntimeError("Unexpected overlap between fitting and held-out cohorts.")

    train_class_counts = distribution(rca_train, "failure_class")
    test_class_counts = distribution(rca_test, "failure_class")

    manifest = {
        "experiment": "rootcause_ai_baseline_v2",
        "manifest_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": PROCESSED_DATA_PATH.name,
        "dataset_sha256": sha256_file(PROCESSED_DATA_PATH),
        "split": {
            "method": "stratified_train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "normal_stratification": "Type",
            "rca_stratification": "failure_class",
            "identifier": "UDI",
        },
        "counts": {
            "total_rows": int(len(df)),
            "clean_normal": int(len(clean_normal)),
            "normal_train": int(len(normal_train)),
            "normal_test": int(len(normal_test)),
            "single_failure_mode": int(len(single_failure)),
            "rca_train": int(len(rca_train)),
            "rca_test": int(len(rca_test)),
            "multi_failure_challenge": int(len(multi_failure)),
            "unlabeled_aggregate_failure_challenge": int(len(unlabeled_aggregate_failure)),
            "aggregate_label_mismatch": int(len(mismatch)),
        },
        "normal_type_distribution": {
            "train": distribution(normal_train, "Type"),
            "test": distribution(normal_test, "Type"),
        },
        "rca_class_distribution": {
            "all": distribution(single_failure, "failure_class"),
            "train": train_class_counts,
            "test": test_class_counts,
        },
        "label_semantics": {
            "anomaly_target": "Machine failure",
            "rca_target": "exactly one active failure-mode column",
            "mismatch_note": (
                "Rows where Machine failure disagrees with whether any failure-mode "
                "flag is active are retained in an explicit audit cohort. The 18 "
                "single-RNF rows remain in the RCA split because RNF is their sole "
                "active failure-mode label; they are not treated as clean normal "
                "records for anomaly evaluation."
            ),
        },
        "cohorts_udi": cohorts,
        "anomaly_evaluation_udi": {
            "normal_test": ids(normal_test),
            "machine_failure_positive_test": ids(aggregate_failures),
            "excluded_label_mismatch": ids(
                df.loc[(~machine_failure) & failure_count.gt(0)]
            ),
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("ROOTCAUSE AI — BASELINE SPLIT MANIFEST V2")
    print("=" * 56)
    for key, value in manifest["counts"].items():
        print(f"{key:42s} {value:>6}")
    print("\nRCA class distribution (train / test):")
    for code in failure_columns:
        print(f"{code:5s} {train_class_counts.get(code, 0):>4} / {test_class_counts.get(code, 0):>4}")
    print("\nNormal Type distribution (train / test):")
    for kind in sorted(set(normal_train["Type"]) | set(normal_test["Type"])):
        print(
            f"{kind:5s} {int((normal_train['Type'] == kind).sum()):>4} / "
            f"{int((normal_test['Type'] == kind).sum()):>4}"
        )
    print(f"\nManifest saved to: {OUTPUT_PATH}")
    print("No models were trained and no production artifacts were modified.")


if __name__ == "__main__":
    main()

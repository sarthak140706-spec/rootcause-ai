from pathlib import Path

from backend.core.preprocessing.loader import load_dataset
from backend.core.preprocessing.validator import validate_dataset
from backend.core.preprocessing.cleaner import clean_dataset
from backend.core.preprocessing.feature_engineering import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai4i_processed.csv"
)


def run_preprocessing_pipeline(
    input_path=None,
    output_path=None,
):
    """
    Run the complete RootCause AI preprocessing pipeline.
    """

    print("=" * 60)
    print("ROOTCAUSE AI - DATA PROCESSING PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # STEP 1 — Load
    # ---------------------------------------------------------

    print("\n[1/4] Loading dataset...")

    df = load_dataset(input_path)

    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")

    # ---------------------------------------------------------
    # STEP 2 — Validate
    # ---------------------------------------------------------

    print("\n[2/4] Validating dataset...")

    validation = validate_dataset(df)

    if validation["warnings"]:
        for warning in validation["warnings"]:
            print(f"WARNING: {warning}")

    if not validation["valid"]:
        print("\nDataset validation FAILED.")

        for error in validation["errors"]:
            print(f"ERROR: {error}")

        raise ValueError(
            "Dataset failed schema validation."
        )

    print("Dataset validation successful.")

    # ---------------------------------------------------------
    # STEP 3 — Clean
    # ---------------------------------------------------------

    print("\n[3/4] Cleaning dataset...")

    cleaned_df = clean_dataset(df)

    print(
        f"Rows after cleaning: {len(cleaned_df):,}"
    )

    # ---------------------------------------------------------
    # STEP 4 — Feature engineering
    # ---------------------------------------------------------

    print("\n[4/4] Engineering features...")

    processed_df = engineer_features(cleaned_df)

    output = (
        Path(output_path)
        if output_path
        else DEFAULT_OUTPUT_PATH
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_df.to_csv(
        output,
        index=False,
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Output: {output}")
    print(f"Rows: {len(processed_df):,}")
    print(f"Columns: {len(processed_df.columns)}")

    return processed_df


if __name__ == "__main__":
    run_preprocessing_pipeline()
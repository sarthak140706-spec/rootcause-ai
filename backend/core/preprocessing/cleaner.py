import pandas as pd


NUMERIC_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

BINARY_COLUMNS = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def clean_dataset(df: pd.DataFrame):
    """
    Clean the validated AI4I dataset without altering the raw source.
    """

    cleaned = df.copy()

    # Normalize column names by removing accidental whitespace.
    cleaned.columns = cleaned.columns.str.strip()

    # Normalize product types.
    cleaned["Type"] = (
        cleaned["Type"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Convert operational features to numeric.
    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

    # Convert labels to numeric.
    for column in BINARY_COLUMNS:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

    # Remove exact duplicate records.
    cleaned = cleaned.drop_duplicates().copy()

    # Remove rows missing critical operational measurements.
    cleaned = cleaned.dropna(
        subset=NUMERIC_COLUMNS
    ).copy()

    # Fill missing binary labels conservatively.
    for column in BINARY_COLUMNS:
        cleaned[column] = (
            cleaned[column]
            .fillna(0)
            .astype(int)
        )

    cleaned.reset_index(drop=True, inplace=True)

    return cleaned
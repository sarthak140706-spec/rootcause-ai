import pandas as pd


REQUIRED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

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

VALID_PRODUCT_TYPES = {"L", "M", "H"}


def validate_dataset(df: pd.DataFrame):
    """
    Validate the structure and basic integrity of the AI4I dataset.
    """

    errors = []
    warnings = []

    # Required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing required columns: {missing_columns}"
        )

        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
        }

    # Empty dataset
    if df.empty:
        errors.append("Dataset contains no records.")

    # Missing values
    missing_values = int(df[REQUIRED_COLUMNS].isnull().sum().sum())

    if missing_values > 0:
        warnings.append(
            f"Dataset contains {missing_values} missing values."
        )

    # Numeric validation
    for column in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[column], errors="coerce")

        invalid_count = int(
            converted.isna().sum() - df[column].isna().sum()
        )

        if invalid_count > 0:
            errors.append(
                f"{column} contains {invalid_count} non-numeric values."
            )

    # Binary label validation
    for column in BINARY_COLUMNS:
        values = set(df[column].dropna().unique())

        if not values.issubset({0, 1}):
            errors.append(
                f"{column} must contain only 0 or 1."
            )

    # Product type validation
    product_types = set(
        df["Type"].dropna().astype(str).str.upper().unique()
    )

    invalid_types = product_types - VALID_PRODUCT_TYPES

    if invalid_types:
        warnings.append(
            f"Unexpected product types detected: {sorted(invalid_types)}"
        )

    # Duplicate UDI
    duplicate_udi = int(df["UDI"].duplicated().sum())

    if duplicate_udi:
        warnings.append(
            f"{duplicate_udi} duplicate UDI values detected."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": missing_values,
        "duplicate_udi": duplicate_udi,
    }
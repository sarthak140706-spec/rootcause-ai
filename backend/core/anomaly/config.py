from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai4i_processed.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
    / "isolation_forest.joblib"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
    / "scaler.joblib"
)

STATS_PATH = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
    / "normal_statistics.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
    / "metadata.joblib"
)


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


CATEGORICAL_FEATURE = "Type"


FAILURE_COLUMNS = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]
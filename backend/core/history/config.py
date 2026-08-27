from pathlib import Path

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PROFILE_PATH = (
    PROJECT_ROOT
    / "models"
    / "history"
    / "failure_profiles.joblib"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "history"
    / "history_scaler.joblib"
)


FAILURE_CLASSES = {
    "TWF": "Tool Wear / Tool Degradation",
    "HDF": "Heat Dissipation / Cooling Failure",
    "PWF": "Power System Failure",
    "OSF": "Mechanical Overstrain",
    "RNF": "Random / Unclassified Failure",
}


FEATURES = NUMERIC_FEATURES
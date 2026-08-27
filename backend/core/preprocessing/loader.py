from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


def load_dataset(file_path=None):
    """
    Load the AI4I predictive-maintenance dataset.

    Parameters
    ----------
    file_path : str or Path, optional
        Custom path to a CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """

    path = Path(file_path) if file_path else DEFAULT_DATASET_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV datasets are currently supported.")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to read dataset: {exc}"
        ) from exc

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df
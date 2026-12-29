
from pathlib import Path

import pandas as pd

from config.config import DATA_PATH


def load_dataset(file_path=DATA_PATH):
    """
    Load the healthcare complaint dataset
    and validate the input file.
    """

    file_path = Path(file_path)

    # Check whether the dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    # Check CSV file format
    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "Invalid file format. Expected a CSV file."
        )

    try:
        # Load dataset
        df = pd.read_csv(file_path)

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            "The dataset file is empty."
        ) from error

    except pd.errors.ParserError as error:
        raise ValueError(
            "Unable to read the CSV dataset."
        ) from error

    # Validate loaded dataset
    if df.empty:
        raise ValueError(
            "Dataset contains no records."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    print(f"Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")

    return df

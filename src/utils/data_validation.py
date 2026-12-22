import pandas as pd

from config.config import SELECTED_FEATURES
from src.exceptions.custom_exceptions import DataLoadingError


def validate_complaint_data(data):

    if not isinstance(data, pd.DataFrame):
        raise DataLoadingError("Input must be a pandas DataFrame.")

    if data.empty:
        raise DataLoadingError("Input complaint data is empty.")

    missing_features = set(SELECTED_FEATURES) - set(data.columns)

    if missing_features:
        raise DataLoadingError(
            f"Missing required features: {sorted(missing_features)}"
        )

    return data[SELECTED_FEATURES].copy()


def validate_training_data(X, y):

    if X.empty or y.empty:
        raise DataLoadingError("Training data cannot be empty.")

    if len(X) != len(y):
        raise DataLoadingError(
            "Features and target must have equal row counts."
        )

    missing_features = set(SELECTED_FEATURES) - set(X.columns)

    if missing_features:
        raise DataLoadingError(
            f"Missing training features: {sorted(missing_features)}"
        )

    return X[SELECTED_FEATURES].copy(), y.copy()

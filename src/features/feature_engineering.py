import pandas as pd

from config.config import SELECTED_FEATURES, TARGET_COLUMN


def prepare_features(df):
    """
    Validate the selected features and separate
    input features (X) from the target (y).
    """

    # Validate input
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a valid Pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check selected feature configuration
    if not SELECTED_FEATURES:
        raise ValueError("No features are configured.")

    if len(SELECTED_FEATURES) != len(set(SELECTED_FEATURES)):
        raise ValueError("Duplicate features found in configuration.")

    # Validate required columns
    required_columns = SELECTED_FEATURES + [TARGET_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # Separate selected features and target
    X = df.loc[:, SELECTED_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    # Validate target
    if y.isnull().any():
        raise ValueError("Target contains missing values.")

    if not y.isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    # Display feature preparation summary
    print("Feature preparation completed successfully.")
    print(f"Selected features: {len(SELECTED_FEATURES)}")
    print(f"Feature data shape: {X.shape}")
    print(f"Target data shape: {y.shape}")

    return X, y
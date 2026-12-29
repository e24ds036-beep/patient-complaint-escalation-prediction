
import pandas as pd

from config.config import TARGET_COLUMN


DATE_COLUMN = "complaint_received_date"
ID_COLUMN = "complaint_id"


def clean_dataset(df):
    """
    Clean and validate the healthcare complaint dataset.

    Parameters:
        df (pd.DataFrame): Raw dataset.

    Returns:
        pd.DataFrame: Cleaned dataset.
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a valid Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot clean an empty dataset.")

    cleaned_df = df.copy()

    initial_rows = len(cleaned_df)

    # 1. Validate required columns
    required_columns = [ID_COLUMN, DATE_COLUMN, TARGET_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in cleaned_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # 2. Remove exact duplicate records
    cleaned_df = cleaned_df.drop_duplicates()

    duplicate_rows_removed = initial_rows - len(cleaned_df)

    # 3. Validate complaint IDs
    if cleaned_df[ID_COLUMN].isnull().any():
        raise ValueError("Complaint IDs contain missing values.")

    duplicate_ids = cleaned_df[ID_COLUMN].duplicated()

    if duplicate_ids.any():
        raise ValueError(
            "Duplicate complaint IDs found. "
            "Review these records before removing them."
        )

    # 4. Handle invalid complaint dates
    cleaned_df[DATE_COLUMN] = pd.to_datetime(
        cleaned_df[DATE_COLUMN],
        errors="coerce"
    )

    invalid_dates = cleaned_df[DATE_COLUMN].isnull().sum()

    cleaned_df = cleaned_df.dropna(
        subset=[DATE_COLUMN]
    )

    # 5. Handle missing target values
    missing_targets = cleaned_df[TARGET_COLUMN].isnull().sum()

    cleaned_df = cleaned_df.dropna(
        subset=[TARGET_COLUMN]
    )

    # 6. Validate target values
    valid_targets = {0, 1}

    if not cleaned_df[TARGET_COLUMN].isin(valid_targets).all():
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    cleaned_df[TARGET_COLUMN] = cleaned_df[
        TARGET_COLUMN
    ].astype(int)

    # 7. Display cleaning summary
    print("Data cleaning completed successfully.")
    print(f"Initial rows: {initial_rows}")
    print(f"Duplicate rows removed: {duplicate_rows_removed}")
    print(f"Invalid dates removed: {invalid_dates}")
    print(f"Missing target rows removed: {missing_targets}")
    print(f"Final dataset shape: {cleaned_df.shape}")

    return cleaned_df

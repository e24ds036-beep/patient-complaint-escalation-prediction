import pandas as pd


def clean_data(df):
    """
    Clean the healthcare complaint dataset.
    """

    df = df.copy()

    # Remove leading and trailing spaces from text columns
    text_cols = df.select_dtypes(include=["object"]).columns

    for col in text_cols:
        df[col] = df[col].str.strip()

    # Convert complaint date into datetime format
    df["complaint_received_date"] = pd.to_datetime(
        df["complaint_received_date"],
        errors="coerce"
    )

    return df

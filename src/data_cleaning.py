
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

print("--- DATA CLEANING VALIDATION ---")

# 1. Check duplicate complaint IDs
print("\n1. Duplicate Complaint IDs:")
print(df["complaint_id"].duplicated().sum())

# 2. Check date format
df["complaint_received_date"] = pd.to_datetime(
    df["complaint_received_date"], errors="coerce"
)

print("\n2. Invalid Dates:")
print(df["complaint_received_date"].isnull().sum())

# 3. Check target variable
print("\n3. Target Variable Distribution:")
print(df["formal_escalation"].value_counts())

# 4. Check categorical values
print("\n4. Categorical Column Values:")
categorical_cols = df.select_dtypes(include="str").columns

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts().head(10))

# 5. Check negative numerical values
print("\n5. Negative Numerical Values:")
numeric_cols = df.select_dtypes(include="number").columns

for col in numeric_cols:
    print(col, ":", (df[col] < 0).sum())

print("\nData validation completed!")

# 6. Check leading and trailing spaces
print("\n--- TEXT SPACE VALIDATION ---")

text_cols = df.select_dtypes(include="str").columns

for col in text_cols:
    spaces = df[col].ne(df[col].str.strip()).sum()
    if spaces > 0:
        print(col, ":", spaces, "extra spaces")

print("\nText validation completed!")

# 7. Check numerical ranges
print("\n--- NUMERICAL RANGE CHECK ---")

numeric_cols = df.select_dtypes(include="number").columns

for col in numeric_cols:
    print(f"\n{col}")
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())

# 8. Validate target values
print("\n--- TARGET VALIDATION ---")
print("Unique target values:")
print(df["formal_escalation"].unique())

print("\nUnexpected target values:")
print(
    df.loc[
        ~df["formal_escalation"].isin([0, 1]),
        "formal_escalation"
    ].unique()
)

# 9. Check date range
print("\n--- DATE RANGE ---")
print("Earliest:", df["complaint_received_date"].min())
print("Latest:", df["complaint_received_date"].max())

print("\nNumerical validation completed!")
# 10. Check missing values
print("\n--- MISSING VALUE CHECK ---")
print(df.isnull().sum())
print("\nTotal Missing Values:", df.isnull().sum().sum())

# 11. Check full-row duplicates
print("\n--- FULL ROW DUPLICATE CHECK ---")
print("Duplicate Rows:", df.duplicated().sum())
# 12. Save cleaned dataset
df.to_csv(
    "dataset/Healthcare_Service_Assurance_Cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Final Shape:", df.shape)
# 13. Verify saved cleaned dataset
cleaned_df = pd.read_csv(
    "dataset/Healthcare_Service_Assurance_Cleaned.csv"
)

print("\n--- CLEANED DATASET VERIFICATION ---")
print("Shape:", cleaned_df.shape)
print("Missing Values:", cleaned_df.isnull().sum().sum())
print("Duplicate Rows:", cleaned_df.duplicated().sum())
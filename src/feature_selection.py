
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

# Display all columns
print("\nTotal Columns:", len(df.columns))

print("\nDataset Columns:")
for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

# Identify target variable
target = "formal_escalation"

print("\nTarget Variable:", target)

# Display target distribution
print("\nTarget Distribution:")
print(df[target].value_counts())

# Inspect complaint-handling columns

handling_columns = [
    "days_to_first_acknowledgement",
    "first_response_met_sla",
    "assigned_handler_experience",
    "interim_update_provided",
    "total_internal_handoffs",
    "apology_offered",
    "days_open_at_snapshot",
    "remedial_action_offered",
    "financial_remedy_offered_usd"
]

print("\n--- Complaint Handling Column Details ---")

for col in handling_columns:
    print(f"\n{col}")
    print(df[col].value_counts().head(10))

import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

# 1. Candidate input features
input_features = [
    "complaint_source",
    "complaint_submission_channel",
    "facility_id",
    "patient_age_group",
    "patient_vulnerability_flag",
    "encounter_type",
    "department_complained_about",
    "complaint_category",
    "complaint_severity_initial",
    "involves_patient_harm",
    "involves_medication",
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "is_repeat_complaint_same_issue",
    "complaint_tone",
    "complaint_word_count",
    "department_complaint_rate_last_12m"
]

# 2. Target variable
target = "formal_escalation"

# 3. Columns to exclude
exclude_columns = [
    "complaint_id",
    "days_to_first_acknowledgement",
    "first_response_met_sla",
    "interim_update_provided",
    "total_internal_handoffs",
    "apology_offered",
    "days_open_at_snapshot",
    "remedial_action_offered",
    "financial_remedy_offered_usd",
    "had_readmission_within_30d"
]

# 4. Columns requiring verification
review_columns = [
    "complaint_received_date",
    "patient_discharge_status",
    "had_adverse_clinical_outcome",
    "assigned_handler_experience",
    "cms_or_state_reportable_incident"
]

# Display results
print("TOTAL DATASET COLUMNS:", len(df.columns))

print("\nCANDIDATE INPUT FEATURES:", len(input_features))
for col in input_features:
    print(col)

print("\nTARGET VARIABLE:", target)

print("\nCOLUMNS TO EXCLUDE:", len(exclude_columns))
for col in exclude_columns:
    print(col)

print("\nCOLUMNS REQUIRING VERIFICATION:", len(review_columns))
for col in review_columns:
    print(col)

# Check whether all column names exist
all_selected = input_features + [target] + exclude_columns + review_columns

missing_columns = [
    col for col in all_selected if col not in df.columns
]

print("\nMISSING COLUMN NAMES:", missing_columns)

print("\nFEATURE SELECTION REVIEW COMPLETED")

import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

# Input features
input_features = [
    "complaint_source",
    "complaint_submission_channel",
    "facility_id",
    "patient_age_group",
    "patient_vulnerability_flag",
    "encounter_type",
    "department_complained_about",
    "complaint_category",
    "complaint_severity_initial",
    "involves_patient_harm",
    "involves_medication",
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "is_repeat_complaint_same_issue",
    "complaint_tone",
    "complaint_word_count",
    "department_complaint_rate_last_12m"
]

# Target
target = "formal_escalation"

# Columns to exclude
exclude_columns = [
    "complaint_id",
    "days_to_first_acknowledgement",
    "first_response_met_sla",
    "interim_update_provided",
    "total_internal_handoffs",
    "apology_offered",
    "days_open_at_snapshot",
    "remedial_action_offered",
    "financial_remedy_offered_usd",
    "had_readmission_within_30d",
    "patient_discharge_status",
    "had_adverse_clinical_outcome",
    "assigned_handler_experience",
    "cms_or_state_reportable_incident"
]

# Keep date separately
date_column = "complaint_received_date"

# Create X and y
X = df[input_features].copy()
y = df[target].copy()

# Keep date for later temporal splitting
dates = pd.to_datetime(df[date_column], errors="coerce")

# Display final results
print("Input features shape:", X.shape)
print("Target shape:", y.shape)
print("Date records:", dates.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nExcluded columns:", len(exclude_columns))
print("\nFeature selection completed successfully!")

# Step 7.2 - Identify categorical and numerical features

# Identify categorical columns
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

# Identify numerical columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("\nCategorical Features:", len(categorical_features))
print(categorical_features)

print("\nNumerical Features:", len(numerical_features))
print(numerical_features)

print("\nFeature Type Identification Completed!")

# Step 7.3 - Inspect categorical feature values

print("\n--- Unique Categorical Values ---")

for col in categorical_features:
    print(f"\n{col}:")
    print(X[col].value_counts().head(15))

# Step 7.4 - Inspect numerical feature distributions

print("\n--- Numerical Feature Statistics ---")

print(X[numerical_features].describe())

print("\n--- Skewness of Numerical Features ---")

print(X[numerical_features].skew())

print("\nNumerical Feature Inspection Completed!")

# Step 7.5 - Check missing values

print("\n--- Missing Values in Input Features ---")
print(X.isnull().sum())

print("\nTotal Missing Values in X:", X.isnull().sum().sum())

print("\nMissing Values in Target:", y.isnull().sum())

print("\nMissing Value Inspection Completed!")

# Step 7.6 - Check duplicate rows

print("\n--- Duplicate Row Inspection ---")

print("Duplicate rows in X:", X.duplicated().sum())

print("Duplicate rows in complete dataset:", df.duplicated().sum())

print("\nDuplicate Inspection Completed!")
# Step 7.7 - Check outliers in numerical features

print("\n--- Outlier Inspection ---")

for col in numerical_features:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = X[
        (X[col] < lower_limit) |
        (X[col] > upper_limit)
    ]

    print(f"\n{col}")
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Outlier Count:", len(outliers))

print("\nOutlier Inspection Completed!")
# Step 7.8 - Inspect outlier ranges

print("\n--- Outlier Range Inspection ---")

for col in numerical_features:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outlier_values = X.loc[
        (X[col] < lower_limit) | (X[col] > upper_limit), col
    ]

    print(f"\nFeature: {col}")
    print("Minimum Outlier Value:", outlier_values.min())
    print("Maximum Outlier Value:", outlier_values.max())
    print("Outlier Percentage:", round(
        len(outlier_values) / len(X) * 100, 2
    ), "%")

print("\nOutlier Range Inspection Completed!")
# Step 7.9 - Check categorical feature cardinality

print("\n--- Categorical Feature Cardinality ---")

for col in categorical_features:
    print(f"{col}: {X[col].nunique()} unique categories")
print("\nCategorical Cardinality Inspection Completed!")

"mentions_legal_action",
"mentions_regulator_or_media",
"financial_impact_to_patient_usd",
X = df[input_features].copy()
print("Selected feature count:", len(input_features))
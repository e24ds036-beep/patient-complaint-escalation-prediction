
import pandas as pd

from config.config import SELECTED_FEATURES

# Valid sample complaint
input_data = {
    "num_issues_raised": [2],
    "prior_complaints_same_patient_12m": [1],
    "prior_complaints_same_dept_30d": [2],
    "complaint_word_count": [100],
    "financial_impact_to_patient_usd": [200],
    "department_complaint_rate_last_12m": [1.5],
    "complaint_source": ["Patient Advocate"],
    "complaint_submission_channel": ["Email"],
    "facility_id": ["FAC0001"],
    "patient_age_group": ["35-49"],
    "patient_vulnerability_flag": ["No"],
    "encounter_type": ["Ambulatory"],
    "department_complained_about": ["Billing & Finance"],
    "complaint_category": ["Billing & Financial"],
    "complaint_severity_initial": ["Medium"],
    "involves_patient_harm": ["No"],
    "involves_medication": ["No"],
    "is_repeat_complaint_same_issue": ["No"],
    "mentions_legal_action": ["No"],
    "mentions_regulator_or_media": ["No"],
    "complaint_tone": ["Neutral"]
}

numeric_columns = [
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "complaint_word_count",
    "financial_impact_to_patient_usd",
    "department_complaint_rate_last_12m"
]


# Input validation function
def validate_input(df):

    if df[SELECTED_FEATURES].isnull().any().any():
        raise ValueError("Missing values detected in complaint details.")

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Invalid data type in {column}.")

    return True


# Test 1: Missing value
print("\n========== MISSING VALUE TEST ==========")

missing_df = pd.DataFrame(input_data)[SELECTED_FEATURES].copy()
missing_df.loc[0, "patient_age_group"] = None

try:
    validate_input(missing_df)
    print("FAILED: Missing value was not detected.")
except ValueError as error:
    print("PASSED:", error)


# Test 2: Incorrect data type
print("\n========== INCORRECT DATA TYPE TEST ==========")

wrong_type_df = pd.DataFrame(input_data)[SELECTED_FEATURES].copy()
wrong_type_df["num_issues_raised"] = "Three"

try:
    validate_input(wrong_type_df)
    print("FAILED: Incorrect data type was not detected.")
except ValueError as error:
    print("PASSED:", error)


print("\n========== TESTING COMPLETED ==========")

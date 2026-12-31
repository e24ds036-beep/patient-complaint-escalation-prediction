

import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load saved model
artifact_path = (
    PROJECT_ROOT
    / "artifacts"
    / "pipeline_complaint_escalation_model.pkl"
)

artifact = joblib.load(artifact_path)
model = artifact["model"]

# Valid sample patient complaint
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

input_df = pd.DataFrame(input_data)[SELECTED_FEATURES]


# Input validation
def validate_input(df):

    if df["num_issues_raised"].iloc[0] < 1:
        raise ValueError("Number of issues must be at least 1.")

    if df["financial_impact_to_patient_usd"].iloc[0] < 0:
        raise ValueError("Financial impact cannot be negative.")

    valid_age_groups = [
        "0-17", "18-34", "35-49",
        "50-64", "65-79", "80+"
    ]

    if df["patient_age_group"].iloc[0] not in valid_age_groups:
        raise ValueError("Invalid patient age group.")

    valid_severity = ["Low", "Medium", "High", "Critical"]

    if df["complaint_severity_initial"].iloc[0] not in valid_severity:
        raise ValueError("Invalid complaint severity.")


# Validate and predict
try:
    validate_input(input_df)

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    risk_index = list(model.classes_).index(1)
    risk = probabilities[risk_index] * 100

    print("\n========== VALIDATED PREDICTION ==========")
    print("Input validation: PASSED")
    print(
        "Prediction:",
        "Escalated" if prediction == 1 else "Not Escalated"
    )
    print(f"Escalation Risk: {risk:.2f}%")
    print("=========================================")

except ValueError as error:
    print("\nInput validation: FAILED")
    print("Error:", error)

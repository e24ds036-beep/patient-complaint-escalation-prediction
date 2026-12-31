
import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load saved model
artifact_path = PROJECT_ROOT / "artifacts" / "pipeline_complaint_escalation_model.pkl"
artifact = joblib.load(artifact_path)
model = artifact["model"]

# Medium-risk sample complaint
input_data = {
    "num_issues_raised": [2],
    "prior_complaints_same_patient_12m": [1],
    "prior_complaints_same_dept_30d": [3],
    "complaint_word_count": [150],
    "financial_impact_to_patient_usd": [500],
    "department_complaint_rate_last_12m": [2.0],
    "complaint_source": ["Patient Advocate"],
    "complaint_submission_channel": ["Email"],
    "facility_id": ["FAC0020"],
    "patient_age_group": ["40-59"],
    "patient_vulnerability_flag": ["No"],
    "encounter_type": ["Ambulatory"],
    "department_complained_about": ["Billing & Finance"],
    "complaint_category": ["Billing & Financial"],
    "complaint_severity_initial": ["Medium"],
    "involves_patient_harm": ["No"],
    "involves_medication": ["No"],
    "is_repeat_complaint_same_issue": ["Yes"],
    "mentions_legal_action": ["No"],
    "mentions_regulator_or_media": ["No"],
    "complaint_tone": ["Frustrated"]
}

input_df = pd.DataFrame(input_data)[SELECTED_FEATURES]

# Prediction
prediction = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]

escalation_index = list(model.classes_).index(1)
risk_percentage = probabilities[escalation_index] * 100

print("\n========== MEDIUM-RISK COMPLAINT PREDICTION ==========")
print("Predicted Result:", "Escalated" if prediction == 1 else "Not Escalated")
print(f"Escalation Risk: {risk_percentage:.2f}%")
print("======================================================")

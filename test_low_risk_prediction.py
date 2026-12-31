
import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load saved model
artifact_path = PROJECT_ROOT / "artifacts" / "pipeline_complaint_escalation_model.pkl"
artifact = joblib.load(artifact_path)
model = artifact["model"]

# Low-risk sample complaint
input_data = {
    "num_issues_raised": [1],
    "prior_complaints_same_patient_12m": [0],
    "prior_complaints_same_dept_30d": [0],
    "complaint_word_count": [50],
    "financial_impact_to_patient_usd": [0],
    "department_complaint_rate_last_12m": [0.17],
    "complaint_source": ["Care Coordinator"],
    "complaint_submission_channel": ["Email"],
    "facility_id": ["FAC0001"],
    "patient_age_group": ["18-29"],
    "patient_vulnerability_flag": ["No"],
    "encounter_type": ["Ambulatory"],
    "department_complained_about": ["Billing & Finance"],
    "complaint_category": ["Billing & Financial"],
    "complaint_severity_initial": ["Low"],
    "involves_patient_harm": ["No"],
    "involves_medication": ["No"],
    "is_repeat_complaint_same_issue": ["No"],
    "mentions_legal_action": ["No"],
    "mentions_regulator_or_media": ["No"],
    "complaint_tone": ["Neutral"]
}

input_df = pd.DataFrame(input_data)[SELECTED_FEATURES]

# Prediction
prediction = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]

escalation_index = list(model.classes_).index(1)
risk_percentage = probabilities[escalation_index] * 100

print("\n========== LOW-RISK COMPLAINT PREDICTION ==========")
print("Predicted Result:", "Escalated" if prediction == 1 else "Not Escalated")
print(f"Escalation Risk: {risk_percentage:.2f}%")
print("===================================================")

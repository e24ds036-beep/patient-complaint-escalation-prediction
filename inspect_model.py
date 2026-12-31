
import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load saved model
artifact_path = PROJECT_ROOT / "artifacts" / "pipeline_complaint_escalation_model.pkl"
artifact = joblib.load(artifact_path)

model = artifact["model"]

# Sample patient complaint details
input_data = {
    "num_issues_raised": [3],
    "prior_complaints_same_patient_12m": [2],
    "prior_complaints_same_dept_30d": [5],
    "complaint_word_count": [250],
    "financial_impact_to_patient_usd": [1500],
    "department_complaint_rate_last_12m": [2.5],
    "complaint_source": ["Patient Advocate"],
    "complaint_submission_channel": ["Email"],
    "facility_id": ["FAC0001"],
    "patient_age_group": ["60-79"],
    "patient_vulnerability_flag": ["Yes"],
    "encounter_type": ["Surgical"],
    "department_complained_about": ["Surgery"],
    "complaint_category": ["Wait Times & Access"],
    "complaint_severity_initial": ["High"],
    "involves_patient_harm": ["Yes"],
    "involves_medication": ["No"],
    "is_repeat_complaint_same_issue": ["Yes"],
    "mentions_legal_action": ["Yes"],
    "mentions_regulator_or_media": ["No"],
    "complaint_tone": ["Angry"]
}

input_df = pd.DataFrame(input_data)[SELECTED_FEATURES]

# Predict
prediction = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]

escalation_index = list(model.classes_).index(1)
risk_percentage = probabilities[escalation_index] * 100

print("\n========== PATIENT COMPLAINT PREDICTION ==========")
print("Predicted Result:", "Escalated" if prediction == 1 else "Not Escalated")
print(f"Escalation Risk: {risk_percentage:.2f}%")
print("==================================================")

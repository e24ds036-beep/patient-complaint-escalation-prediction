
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

# Same patient complaint input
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

# Run the same prediction five times
results = []

print("\n========== PREDICTION CONSISTENCY TEST ==========\n")

for i in range(5):
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    risk_index = list(model.classes_).index(1)
    risk = probabilities[risk_index] * 100

    result = {
        "prediction": prediction,
        "risk": risk
    }

    results.append(result)

    label = "Escalated" if prediction == 1 else "Not Escalated"

    print(f"Test {i + 1}: {label} | Risk: {risk:.2f}%")

# Check consistency
predictions = [result["prediction"] for result in results]
risks = [result["risk"] for result in results]

if len(set(predictions)) == 1 and all(
    abs(risk - risks[0]) < 1e-10 for risk in risks
):
    print("\nCONSISTENCY TEST: PASSED")
    print("Same input produced the same prediction and risk.")
else:
    print("\nCONSISTENCY TEST: FAILED")

print("\n=================================================")

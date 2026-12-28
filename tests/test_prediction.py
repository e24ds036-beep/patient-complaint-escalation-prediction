
from src.prediction.predictor import predict_complaint


def test_prediction_output():
    sample_complaint = {
        "num_issues_raised": 2,
        "prior_complaints_same_patient_12m": 1,
        "prior_complaints_same_dept_30d": 2,
        "complaint_word_count": 50,
        "financial_impact_to_patient_usd": 100,
        "department_complaint_rate_last_12m": 0.15,
        "complaint_source": "Patient",
        "complaint_submission_channel": "Online",
        "facility_id": "F001",
        "patient_age_group": "Adult",
        "patient_vulnerability_flag": "No",
        "encounter_type": "Outpatient",
        "department_complained_about": "Emergency",
        "complaint_category": "Service",
        "complaint_severity_initial": "High",
        "involves_patient_harm": "No",
        "involves_medication": "No",
        "is_repeat_complaint_same_issue": "No",
        "mentions_legal_action": "No",
        "mentions_regulator_or_media": "No",
        "complaint_tone": "Negative"
    }

    result = predict_complaint(sample_complaint)

    assert result["prediction"] in [0, 1]
    assert 0 <= result["escalation_probability"] <= 1
    assert result["prediction_label"] in [
        "Escalated",
        "Not Escalated"
    ]


from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "dataset" / "Healthcare_Service_Assurance.csv"

TARGET_COLUMN = "formal_escalation"

SELECTED_FEATURES = [
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "complaint_word_count",
    "financial_impact_to_patient_usd",
    "department_complaint_rate_last_12m",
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
    "is_repeat_complaint_same_issue",
    "mentions_legal_action",
    "mentions_regulator_or_media",
    "complaint_tone"
]

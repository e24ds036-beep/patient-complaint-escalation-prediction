
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERICAL_FEATURES = [
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "complaint_word_count",
    "financial_impact_to_patient_usd",
    "department_complaint_rate_last_12m"
]

CATEGORICAL_FEATURES = [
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

def build_preprocessor():
    return ColumnTransformer([
        ("numerical", StandardScaler(), NUMERICAL_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
    ])


import numpy as np
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

DATA_PATH = PROJECT_ROOT / "dataset" / "Healthcare_Service_Assurance.csv"

df = pd.read_csv(DATA_PATH)

NUMERICAL_FEATURES = [
    "num_issues_raised",
    "prior_complaints_same_patient_12m",
    "prior_complaints_same_dept_30d",
    "complaint_word_count",
    "financial_impact_to_patient_usd",
    "department_complaint_rate_last_12m"
]

CATEGORICAL_FEATURES = [
    feature for feature in SELECTED_FEATURES
    if feature not in NUMERICAL_FEATURES
]

VALID_CATEGORIES = {
    feature: set(df[feature].dropna().unique())
    for feature in CATEGORICAL_FEATURES
}


def validate_input(input_data):

    errors = []

    missing_features = [
        feature for feature in SELECTED_FEATURES
        if feature not in input_data
    ]

    if missing_features:
        errors.append(f"Missing features: {missing_features}")
        return errors

    for feature in SELECTED_FEATURES:

        value = input_data[feature]

        if pd.isna(value):
            errors.append(f"{feature}: Missing value")
            continue

        if feature in NUMERICAL_FEATURES:

            if isinstance(value, (bool, np.bool_)):
                errors.append(f"{feature}: Boolean value is invalid")
                continue

            if not isinstance(value, (int, float, np.integer, np.floating)):
                errors.append(f"{feature}: Must be numeric")
                continue

            if not np.isfinite(value):
                errors.append(f"{feature}: Must be a finite number")
                continue

            if value < 0:
                errors.append(f"{feature}: Negative values are not allowed")

            if feature == "num_issues_raised" and value < 1:
                errors.append("num_issues_raised: Must be at least 1")

        else:

            if value not in VALID_CATEGORIES[feature]:
                errors.append(
                    f"{feature}: Invalid category '{value}'"
                )

    return errors


# Create a valid sample using an actual dataset record
valid_input = df[SELECTED_FEATURES].iloc[0].to_dict()

print("\n========== COMPLETE 21-FEATURE VALIDATION ==========")

# Test 1: Valid input
errors = validate_input(valid_input)

if not errors:
    print("\nPASSED: All 21 features are valid.")
else:
    print("\nFAILED:", errors)


# Test 2: Missing feature
missing_input = valid_input.copy()
missing_input["patient_age_group"] = None

errors = validate_input(missing_input)

if errors:
    print("\nPASSED: Missing feature value detected.")
else:
    print("\nFAILED: Missing value was not detected.")


# Test 3: Invalid category
invalid_category_input = valid_input.copy()
invalid_category_input["patient_age_group"] = "Invalid Age"

errors = validate_input(invalid_category_input)

if errors:
    print("\nPASSED: Invalid category detected.")
else:
    print("\nFAILED: Invalid category was not detected.")


# Test 4: Incorrect numerical data type
invalid_type_input = valid_input.copy()
invalid_type_input["num_issues_raised"] = "Three"

errors = validate_input(invalid_type_input)

if errors:
    print("\nPASSED: Incorrect numerical type detected.")
else:
    print("\nFAILED: Incorrect type was not detected.")


# Test 5: Negative numerical value
negative_input = valid_input.copy()
negative_input["financial_impact_to_patient_usd"] = -100

errors = validate_input(negative_input)

if errors:
    print("\nPASSED: Negative numerical value detected.")
else:
    print("\nFAILED: Negative value was not detected.")


print("\n========== VALIDATION TESTING COMPLETED ==========")

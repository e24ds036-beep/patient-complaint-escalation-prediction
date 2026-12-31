
import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load dataset
data_path = PROJECT_ROOT / "dataset" / "Healthcare_Service_Assurance.csv"
df = pd.read_csv(data_path)

# Load saved model
model_path = PROJECT_ROOT / "artifacts" / "pipeline_complaint_escalation_model.pkl"
artifact = joblib.load(model_path)

model = artifact["model"]

# Create a valid complaint using an actual dataset record
input_data = df[SELECTED_FEATURES].iloc[[0]].copy()

# Insert an unexpected category
input_data.loc[:, "patient_age_group"] = "Unexpected_Category"

print("\n========== UNEXPECTED CATEGORY TEST ==========")

try:
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    result = "Escalated" if prediction[0] == 1 else "Not Escalated"

    print("PASSED: Model handled the unexpected category.")
    print("Prediction:", result)
    print(f"Escalation Risk: {probability:.2%}")

except Exception as error:
    print("FAILED: Model could not handle the unexpected category.")
    print("Error:", error)

print("\n========== TEST COMPLETED ==========")

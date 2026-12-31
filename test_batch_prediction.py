
import joblib
import pandas as pd

from config.config import PROJECT_ROOT, SELECTED_FEATURES

# Load dataset
data_path = PROJECT_ROOT / "dataset" / "Healthcare_Service_Assurance.csv"
df = pd.read_csv(data_path)

# Load trained model
model_path = PROJECT_ROOT / "artifacts" / "pipeline_complaint_escalation_model.pkl"
artifact = joblib.load(model_path)

model = artifact["model"]

# Select 5 complaints for batch testing
batch_input = df[SELECTED_FEATURES].iloc[:5].copy()

print("\n========== BATCH PREDICTION TEST ==========")

try:
    predictions = model.predict(batch_input)
    probabilities = model.predict_proba(batch_input)[:, 1]

    results = pd.DataFrame({
        "Complaint_No": range(1, len(batch_input) + 1),
        "Prediction": [
            "Escalated" if prediction == 1 else "Not Escalated"
            for prediction in predictions
        ],
        "Escalation_Risk": [
            f"{probability:.2%}" for probability in probabilities
        ]
    })

    print("\nBatch Prediction Results:\n")
    print(results.to_string(index=False))

    if len(predictions) == len(batch_input):
        print("\nPASSED: All complaints received predictions.")
    else:
        print("\nFAILED: Prediction count mismatch.")

except Exception as error:
    print("\nFAILED: Batch prediction error.")
    print("Error:", error)

print("\n========== BATCH TEST COMPLETED ==========")

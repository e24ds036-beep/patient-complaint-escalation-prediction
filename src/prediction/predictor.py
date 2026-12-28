import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "pipeline_complaint_escalation_model.pkl"
)

def predict_complaint(complaint_data):
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    selected_features = artifact["selected_features"]

    input_data = pd.DataFrame(
        [complaint_data],
        columns=selected_features
    )

    processed_data = preprocessor.transform(input_data)

    prediction = model.predict(processed_data)[0]
    probability = model.predict_proba(processed_data)[0][1]

    return {
        "prediction": int(prediction),
        "prediction_label": (
            "Escalated" if prediction == 1 else "Not Escalated"
        ),
        "escalation_probability": round(float(probability), 4)
    }

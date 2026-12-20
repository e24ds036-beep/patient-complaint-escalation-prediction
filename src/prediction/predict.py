
import pandas as pd
import joblib


def predict_complaint(data, model_path):

    pipeline = joblib.load(model_path)

    input_data = pd.DataFrame(data)
    features = pipeline["selected_features"]

    missing_features = set(features) - set(input_data.columns)

    if missing_features:
        raise ValueError(
            f"Missing required features: {sorted(missing_features)}"
        )

    input_data = input_data[features]

    processed_data = pipeline["preprocessor"].transform(input_data)

    model = pipeline["model"]
    predictions = model.predict(processed_data)

    probabilities = model.predict_proba(processed_data)[:, 1]

    return pd.DataFrame({
        "Predicted_Escalation": [
            "Escalated" if p == 1 else "Not Escalated"
            for p in predictions
        ],
        "Escalation_Probability": probabilities.round(4)
    })

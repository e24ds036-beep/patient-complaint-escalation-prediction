
import joblib
from pathlib import Path

def save_model(model, preprocessor, selected_features, model_path):

    model_artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "selected_features": selected_features
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model_artifact, model_path)

    return model_path

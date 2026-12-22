
from config.config import SELECTED_FEATURES

def select_features(data):
    missing_features = [
        feature for feature in SELECTED_FEATURES
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    return data[SELECTED_FEATURES].copy()

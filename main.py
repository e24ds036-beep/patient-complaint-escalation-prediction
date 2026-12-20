
from config.config import SELECTED_FEATURES, PROJECT_ROOT
from src.preprocessing.data_loader import load_data
from src.preprocessing.data_splitter import split_data
from src.preprocessing.preprocessor import build_preprocessor
from src.features.feature_selection import select_features
from src.models.train_models import train_models
from src.models.save_model import save_model
from src.evaluation.evaluate import evaluate_models


def run_training_pipeline():

    X, y = load_data()
    X = select_features(X)

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    trained_models = train_models(X_train_processed, y_train)

    results = evaluate_models(
        trained_models,
        X_test_processed,
        y_test
    )

    final_model = trained_models["Logistic Regression"]

    model_path = PROJECT_ROOT / "artifacts" / "final_complaint_escalation_model.pkl"

    save_model(
        final_model,
        preprocessor,
        SELECTED_FEATURES,
        model_path
    )

    return trained_models, preprocessor, results

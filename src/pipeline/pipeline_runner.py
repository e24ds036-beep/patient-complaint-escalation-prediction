from src.data.data_loader import load_dataset
from src.data.data_cleaning import clean_dataset
from src.features.feature_engineering import prepare_features
from src.preprocessing.data_preprocessing import split_data
from src.models.model_pipeline import build_model_pipeline
from src.evaluation.model_evaluation import evaluate_model


def run_training_pipeline():
    """
    Execute the complete patient complaint escalation
    prediction workflow.
    """

    print("\n========== ML PIPELINE STARTED ==========\n")

    # 1. Load dataset
    df = load_dataset()

    # 2. Clean dataset
    cleaned_df = clean_dataset(df)

    # 3. Prepare selected features and target
    X, y = prepare_features(cleaned_df)

    # 4. Split training and testing data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Build and train ML pipeline
    model = build_model_pipeline(X_train, y_train)

    # 6. Evaluate trained model
    results, confusion_matrix = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\n========== ML PIPELINE COMPLETED ==========")

    return model, results, confusion_matrix
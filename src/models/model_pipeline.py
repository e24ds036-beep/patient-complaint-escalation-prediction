from sklearn.pipeline import Pipeline

from src.preprocessing.data_preprocessing import build_preprocessor
from src.models.model_training import train_model


def build_model_pipeline(X_train, y_train):
    """
    Combine preprocessing and Logistic Regression
    into a single machine learning pipeline.
    """

    if X_train is None or X_train.empty:
        raise ValueError("Training features are empty.")

    if y_train is None or len(y_train) == 0:
        raise ValueError("Training target is empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have equal rows."
        )

    # Build preprocessing transformations
    preprocessor = build_preprocessor(X_train)

    # Fit preprocessing on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Train Logistic Regression model
    model = train_model(X_train_processed, y_train)

    # Combine preprocessing and trained model
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    print("Complete ML pipeline created successfully.")

    return model_pipeline
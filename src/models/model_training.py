import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from config.model_config import RANDOM_STATE


def train_model(X_train, y_train):
    """
    Train a class-balanced Logistic Regression model.

    Class weights are calculated automatically to handle
    the imbalance in complaint escalation data.
    """

    if X_train is None or X_train.shape[0] == 0:
        raise ValueError("Training features are empty.")

    if y_train is None or len(y_train) == 0:
        raise ValueError("Training target is empty.")

    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Training features and target must have equal rows."
        )

    if len(set(y_train)) < 2:
        raise ValueError(
            "Training target must contain at least two classes."
        )

    # Calculate balanced class weights
    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))

    # Initialize Logistic Regression
    model = LogisticRegression(
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        max_iter=1000,
        solver="lbfgs"
    )

    # Train the model
    model.fit(X_train, y_train)

    print("Logistic Regression model trained successfully.")
    print(f"Class weights: {class_weights}")

    return model 
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model using classification metrics.
    """

    if X_test is None or len(X_test) == 0:
        raise ValueError("Testing features are empty.")

    if y_test is None or len(y_test) == 0:
        raise ValueError("Testing target is empty.")

    if len(X_test) != len(y_test):
        raise ValueError("Test features and target size mismatch.")

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate prediction probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    # Generate confusion matrix
    matrix = confusion_matrix(y_test, predictions)

    print("\nModel Evaluation Results")
    print("------------------------")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return results, matrix 
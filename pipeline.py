
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)

from main import prepare_training_data
from config.config import SELECTED_FEATURES, PROJECT_ROOT


def run_pipeline():

    print("Starting Patient Complaint Escalation Pipeline...")

    # 1. Data preparation
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_training_data()

    print("Data preparation completed.")

    # 2. Model training
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Model training completed.")

    # 3. Testing and prediction
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    print("Model testing completed.")

    # 4. Model evaluation
    results = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_probability)
    }

    print("\nModel Evaluation Results:")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 5. Output directories
    project_root = Path(PROJECT_ROOT)
    artifact_dir = project_root / "artifacts"
    output_dir = project_root / "outputs"

    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 6. Save evaluation results
    pd.DataFrame([results]).to_csv(
        output_dir / "pipeline_evaluation_results.csv",
        index=False
    )

    # 7. Save confusion matrix graph
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Not Escalated", "Escalated"],
        cmap="Blues"
    )

    display.ax_.set_title("Patient Complaint Escalation - Confusion Matrix")

    plt.tight_layout()
    plt.savefig(
        output_dir / "pipeline_confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # 8. Save trained model separately
    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "selected_features": SELECTED_FEATURES
        },
        artifact_dir / "pipeline_complaint_escalation_model.pkl"
    )

    print("\nPipeline completed successfully!")
    print("Model and evaluation results saved.")


if __name__ == "__main__":
    run_pipeline()
    
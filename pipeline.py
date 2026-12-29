
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

from config.config import PROJECT_ROOT, SELECTED_FEATURES
from src.pipeline.pipeline_runner import run_training_pipeline


def run_pipeline():
    """
    Execute the complete ML pipeline,
    evaluate the model and save project outputs.
    """

    print("\nStarting Patient Complaint Escalation Pipeline...")

    # 1. Run complete ML workflow
    model, results, matrix = run_training_pipeline()

    # 2. Create output directories
    artifact_dir = PROJECT_ROOT / "artifacts"
    output_dir = PROJECT_ROOT / "outputs"

    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Save evaluation results
    results_df = pd.DataFrame([results])

    results_df.to_csv(
        output_dir / "pipeline_evaluation_results.csv",
        index=False
    )

    # 4. Save confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Escalated", "Escalated"]
    )

    display.plot(cmap="Blues")
    display.ax_.set_title(
        "Patient Complaint Escalation - Confusion Matrix"
    )

    plt.tight_layout()
    plt.savefig(
        output_dir / "pipeline_confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # 5. Save trained ML pipeline
    joblib.dump(
        {
            "model": model,
            "selected_features": SELECTED_FEATURES
        },
        artifact_dir / "pipeline_complaint_escalation_model.pkl"
    )

    print("\nEvaluation results saved.")
    print("Confusion matrix saved.")
    print("Trained model saved.")
    print("\nPipeline completed successfully!")

    return model, results


if __name__ == "__main__":
    run_pipeline()

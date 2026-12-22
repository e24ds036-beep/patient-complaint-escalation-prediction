import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.logging.logger import get_logger

logger = get_logger(__name__)


def evaluate_models(trained_models, X_test, y_test):

    try:
        results = []

        for name, model in trained_models.items():

            logger.info("Evaluating model: %s", name)

            predictions = model.predict(X_test)

            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(X_test)[:, 1]
            else:
                scores = model.decision_function(X_test)

            results.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1_Score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC_AUC": roc_auc_score(y_test, scores)
            })

        evaluation_results = pd.DataFrame(results).sort_values(
            by="F1_Score",
            ascending=False
        )

        logger.info("Model evaluation completed successfully.")

        return evaluation_results

    except Exception:
        logger.exception("Model evaluation failed.")
        raise

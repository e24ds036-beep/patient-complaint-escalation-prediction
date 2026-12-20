
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

def evaluate_models(trained_models, X_test, y_test):

    results = []

    for name, model in trained_models.items():
        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1_Score": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, scores)
        })

    return pd.DataFrame(results).sort_values(
        by="F1_Score", ascending=False
    )

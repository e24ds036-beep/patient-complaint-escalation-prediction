from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.exceptions.custom_exceptions import ModelTrainingError
from src.logging.logger import get_logger

logger = get_logger(__name__)


def train_models(X_train, y_train):

    try:
        scale_pos_weight = (
            (y_train == 0).sum() / (y_train == 1).sum()
        )

        models = {
            "Logistic Regression": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            ),
            "Decision Tree": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),
            "SVM": LinearSVC(
                class_weight="balanced",
                random_state=42
            ),
            "XGBoost": XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )
        }

        trained_models = {}

        for name, model in models.items():
            logger.info("Training started: %s", name)
            model.fit(X_train, y_train)
            trained_models[name] = model
            logger.info("Training completed: %s", name)

        return trained_models

    except Exception as error:
        logger.exception("Model training failed.")
        raise ModelTrainingError(str(error)) from error

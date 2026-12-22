from config.config import SELECTED_FEATURES, PROJECT_ROOT
from src.preprocessing.data_loader import load_data
from src.preprocessing.data_splitter import split_data
from src.preprocessing.preprocessor import build_preprocessor
from src.feature_selection.feature_selector import select_features
from src.utils.data_validation import validate_training_data
from src.logging.logger import get_logger
from src.exceptions.custom_exceptions import ProjectException

logger = get_logger(__name__)


def prepare_training_data():
    try:
        X, y = load_data()
        X = select_features(X)
        X, y = validate_training_data(X, y)

        X_train, X_test, y_train, y_test = split_data(X, y)

        preprocessor = build_preprocessor()
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        return (
            X_train_processed,
            X_test_processed,
            y_train,
            y_test,
            preprocessor
        )

    except Exception as error:
        logger.exception("Data preparation failed.")
        raise ProjectException(str(error)) from error


if __name__ == "__main__":
    prepare_training_data()

import joblib

from src.logging.logger import get_logger
from src.exceptions.custom_exceptions import ProjectException

logger = get_logger(__name__)


def load_saved_model(model_path):

    try:
        logger.info("Loading model artifact: %s", model_path)

        artifact = joblib.load(model_path)

        required_keys = {"model", "preprocessor", "selected_features"}

        if not required_keys.issubset(artifact):
            raise ValueError("Invalid model artifact structure.")

        logger.info("Model artifact loaded successfully.")

        return artifact

    except Exception as error:
        logger.exception("Model loading failed.")
        raise ProjectException(str(error)) from error

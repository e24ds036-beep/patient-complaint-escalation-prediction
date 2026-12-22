import pandas as pd

from config.config import DATA_PATH, TARGET_COLUMN
from src.exceptions.custom_exceptions import DataLoadingError
from src.logging.logger import get_logger

logger = get_logger(__name__)


def load_data():

    try:
        logger.info("Dataset loading started.")

        data = pd.read_csv(DATA_PATH)

        if TARGET_COLUMN not in data.columns:
            raise DataLoadingError(
                f"Target column '{TARGET_COLUMN}' not found."
            )

        X = data.drop(columns=[TARGET_COLUMN])
        y = data[TARGET_COLUMN]

        logger.info("Dataset loaded successfully: %s rows.", len(data))

        return X, y

    except Exception as error:
        logger.exception("Dataset loading failed.")
        raise DataLoadingError(str(error)) from error

import pandas as pd

from src.utils.data_validation import validate_complaint_data
from src.models.load_model import load_saved_model
from src.exceptions.custom_exceptions import PredictionError
from src.logging.logger import get_logger

logger = get_logger(__name__)


def predict_complaint(data, model_path):

    try:
        logger.info("Complaint prediction started.")

        input_data = pd.DataFrame(data)
        input_data = validate_complaint_data(input_data)

        pipeline = load_saved_model(model_path)

        processed_data = pipeline["preprocessor"].transform(input_data)

        model = pipeline["model"]
        predictions = model.predict(processed_data)
        probabilities = model.predict_proba(processed_data)[:, 1]

        result = pd.DataFrame({
            "Predicted_Escalation": [
                "Escalated" if p == 1 else "Not Escalated"
                for p in predictions
            ],
            "Escalation_Probability": probabilities.round(4)
        })

        logger.info("Complaint prediction completed successfully.")
        return result

    except Exception as error:
        logger.exception("Complaint prediction failed.")
        raise PredictionError(str(error)) from error

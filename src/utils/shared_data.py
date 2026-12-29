"""
Shared storage for pipeline outputs.
"""


class SharedData:
    def __init__(self):
        self.model = None
        self.evaluation_results = None
        self.confusion_matrix = None
        self.predictions = None

    def store_results(self, model, results, matrix, predictions=None):
        """Store trained model and evaluation outputs."""

        self.model = model
        self.evaluation_results = results
        self.confusion_matrix = matrix
        self.predictions = predictions

    def get_results(self):
        """Retrieve stored pipeline outputs."""

        if self.model is None:
            raise ValueError("No trained model is available.")

        return {
            "model": self.model,
            "evaluation_results": self.evaluation_results,
            "confusion_matrix": self.confusion_matrix,
            "predictions": self.predictions
        }


shared_data = SharedData()
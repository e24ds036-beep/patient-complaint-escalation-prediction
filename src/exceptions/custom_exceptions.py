class ProjectException(Exception):
    """Base exception for the patient complaint prediction project."""
    pass


class DataLoadingError(ProjectException):
    """Raised when dataset loading fails."""
    pass


class ModelTrainingError(ProjectException):
    """Raised when model training fails."""
    pass


class PredictionError(ProjectException):
    """Raised when prediction fails."""
    pass

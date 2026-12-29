class ProjectError(Exception):
    """Base exception for the patient complaint prediction project."""
    pass


class DataLoadingError(ProjectError):
    """Raised when dataset loading fails."""
    pass


class DataCleaningError(ProjectError):
    """Raised when data cleaning fails."""
    pass


class FeaturePreparationError(ProjectError):
    """Raised when feature preparation fails."""
    pass


class ModelTrainingError(ProjectError):
    """Raised when model training fails."""
    pass


class ModelEvaluationError(ProjectError):
    """Raised when model evaluation fails."""
    pass


class PipelineExecutionError(ProjectError):
    """Raised when pipeline execution fails."""
    pass
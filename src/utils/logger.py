import logging
from pathlib import Path

from config.config import PROJECT_ROOT


def get_logger(name):
    """
    Configure and return a project-wide logger.
    """

    log_directory = PROJECT_ROOT / "outputs" / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)

    log_file = log_directory / "application.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        # File logging
        file_handler = logging.FileHandler(
            log_file,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        # Console logging
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
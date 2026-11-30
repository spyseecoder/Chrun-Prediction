"""Structured application logging configuration under logs/application/."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pythonjsonlogger.json import JsonFormatter


def configure_application_logger(
    log_dir: Path,
    log_filename: str = "api.log",
    level: str = "INFO",
    logger_name: str = "churn_prediction.api",
) -> logging.Logger:
    """Configure a rotating JSON file logger for runtime API events."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_filename

    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # Avoid adding duplicate handlers across repeated app factory calls in tests
    if not any(
        isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == log_path.resolve()
        for h in logger.handlers
    ):
        formatter = JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        file_handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

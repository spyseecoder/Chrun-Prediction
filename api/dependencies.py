"""Shared FastAPI dependencies for accessing startup-loaded model services."""

import logging

from fastapi import Request

from churn_prediction.models.inference import ChurnInferenceService
from churn_prediction.models.model_manager import ModelLoadError, ModelManager


def get_model_manager(request: Request) -> ModelManager:
    """Return the startup-initialized ModelManager from application state."""
    manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
    if manager is None:
        raise ModelLoadError("Model manager is not initialized.")
    return manager


def get_loaded_model_manager(request: Request) -> ModelManager:
    """Ensure the model artifact is loaded before serving model metadata or predictions."""
    manager = get_model_manager(request)
    if not manager.is_loaded:
        raise ModelLoadError("Model artifact is unavailable.")
    return manager


def get_inference_service(request: Request) -> ChurnInferenceService:
    """Return the framework-independent inference service backed by the loaded model."""
    manager = get_loaded_model_manager(request)
    service: ChurnInferenceService | None = getattr(request.app.state, "inference_service", None)
    if service is None:
        return ChurnInferenceService(manager)
    return service


def get_api_logger(request: Request) -> logging.Logger:
    """Return the application logger configured for logs/application/."""
    logger: logging.Logger | None = getattr(request.app.state, "logger", None)
    if logger is None:
        return logging.getLogger("churn_prediction.api")
    return logger

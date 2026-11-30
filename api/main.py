"""FastAPI application entrypoint, startup lifecycle, logging, and error handlers."""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from time import perf_counter
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from api.routes.explain import router as explain_router  # noqa: E402
from api.routes.health import router as health_router  # noqa: E402
from api.routes.model import router as model_router  # noqa: E402
from api.routes.prediction import BatchSizeExceededError, router as prediction_router  # noqa: E402
from api.schemas.response import ErrorDetail, ErrorResponse  # noqa: E402
from churn_prediction.models.inference import (  # noqa: E402
    ChurnInferenceService,
    InferenceValidationError,
    PredictionExecutionError,
)
from churn_prediction.models.model_manager import ModelLoadError, ModelManager  # noqa: E402
from churn_prediction.utils.config import (  # noqa: E402
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)
from churn_prediction.utils.logging import configure_application_logger  # noqa: E402


def _error_json_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    """Build a standardized JSON error response without internal exception details."""
    body = ErrorResponse(
        status_code=status_code,
        isSuccess=False,
        error=ErrorDetail(code=code, message=message, details=details),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def create_app(
    project_root: Path | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI churn prediction application."""
    root = get_project_root(project_root)
    project_cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")
    serving_cfg = model_cfg["serving"]

    log_dir = resolve_project_path(project_cfg["paths"]["application_logs_dir"], root)
    logger = configure_application_logger(
        log_dir=log_dir,
        log_filename=serving_cfg["log_filename"],
        level=project_cfg["logging"]["level"],
    )
    max_body_bytes = int(serving_cfg["max_request_body_bytes"])

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info("Application startup initiated")
        manager = model_manager or ModelManager(project_root=root)
        application.state.model_manager = manager
        application.state.logger = logger

        try:
            meta = manager.load()
            service = ChurnInferenceService(manager)
            service.init_explainer()
            application.state.inference_service = service
            logger.info(
                "Frozen model and SHAP explainers loaded successfully",
                extra={
                    "model_name": meta.model_name,
                    "model_type": meta.model_type,
                    "calibration_method": meta.calibration_method,
                    "artifact_sha256": meta.artifact_sha256,
                    "expected_feature_count": meta.expected_feature_count,
                },
            )
        except ModelLoadError as exc:
            application.state.inference_service = None
            logger.error("Model loading failed during startup", extra={"error_type": type(exc).__name__})

        try:
            yield
        finally:
            logger.info("Application shutdown completed")

    application = FastAPI(
        title="Customer Churn Prediction API",
        description=(
            "Production inference API for Customer Churn Prediction & Retention Intelligence "
            "serving the frozen isotonic-calibrated XGBoost model."
        ),
        version=str(project_cfg["project"]["version"]),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    @application.middleware("http")
    async def request_guard_and_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > max_body_bytes:
                    logger.warning(
                        "Rejected oversized request body",
                        extra={"path": request.url.path, "content_length": int(content_length)},
                    )
                    return _error_json_response(
                        status_code=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=f"Request payload exceeds maximum limit of {max_body_bytes} bytes.",
                    )
            except ValueError:
                return _error_json_response(
                    status_code=400,
                    code="BAD_REQUEST",
                    message="Invalid Content-Length header.",
                )

        body = await request.body()
        if len(body) > max_body_bytes:
            logger.warning(
                "Rejected oversized streamed request body",
                extra={"path": request.url.path, "body_bytes": len(body)},
            )
            return _error_json_response(
                status_code=413,
                code="PAYLOAD_TOO_LARGE",
                message=f"Request payload exceeds maximum limit of {max_body_bytes} bytes.",
            )

        start = perf_counter()
        response = await call_next(request)
        duration_ms = round((perf_counter() - start) * 1000.0, 2)
        logger.info(
            "API request processed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized = [
            {
                "field": ".".join(str(loc) for loc in err.get("loc", []) if loc != "body"),
                "reason": str(err.get("msg", "Invalid value.")),
            }
            for err in exc.errors()
        ]
        logger.warning(
            "Request validation failure",
            extra={"path": request.url.path, "error_count": len(sanitized)},
        )
        return _error_json_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Invalid customer input.",
            details=sanitized,
        )

    @application.exception_handler(InferenceValidationError)
    async def inference_validation_handler(request: Request, exc: InferenceValidationError) -> JSONResponse:
        logger.warning(
            "Inference validation failure",
            extra={"path": request.url.path, "reason": str(exc)},
        )
        return _error_json_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=str(exc),
        )

    @application.exception_handler(BatchSizeExceededError)
    async def batch_overflow_handler(request: Request, exc: BatchSizeExceededError) -> JSONResponse:
        logger.warning(
            "Batch size limit exceeded",
            extra={"path": request.url.path, "reason": str(exc)},
        )
        return _error_json_response(
            status_code=413,
            code="PAYLOAD_TOO_LARGE",
            message=str(exc),
        )

    @application.exception_handler(ModelLoadError)
    async def model_unavailable_handler(request: Request, exc: ModelLoadError) -> JSONResponse:
        logger.error("Model unavailable for request", extra={"path": request.url.path})
        return _error_json_response(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message="Model artifact is unavailable.",
        )

    @application.exception_handler(PredictionExecutionError)
    async def prediction_failure_handler(request: Request, exc: PredictionExecutionError) -> JSONResponse:
        logger.error("Prediction execution failure", extra={"path": request.url.path})
        return _error_json_response(
            status_code=500,
            code="PREDICTION_ERROR",
            message="Unable to complete prediction.",
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error", extra={"path": request.url.path})
        return _error_json_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An internal server error occurred.",
        )

    application.include_router(health_router)
    application.include_router(model_router)
    application.include_router(prediction_router)
    application.include_router(explain_router)
    return application


app = create_app()

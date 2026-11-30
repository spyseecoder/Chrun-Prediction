"""Health check endpoint."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from api.dependencies import get_model_manager
from api.schemas.response import ErrorDetail, ErrorResponse, HealthData, HealthResponse
from churn_prediction.models.model_manager import ModelManager

router = APIRouter(prefix="/api/v1", tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Check API and model readiness",
)
def health_check(
    model_manager: ModelManager = Depends(get_model_manager),
) -> HealthResponse | JSONResponse:
    """Report API availability and whether the frozen model is loaded."""
    if not model_manager.is_loaded:
        payload = ErrorResponse(
            status_code=503,
            isSuccess=False,
            error=ErrorDetail(
                code="MODEL_UNAVAILABLE",
                message="Service degraded: model artifact is not loaded.",
            ),
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return HealthResponse(
        status_code=200,
        isSuccess=True,
        data=HealthData(
            api_status="ok",
            model_loaded=True,
            service_status="healthy",
        ),
    )

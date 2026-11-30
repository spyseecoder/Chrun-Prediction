"""Model metadata endpoint."""

from fastapi import APIRouter, Depends

from api.dependencies import get_loaded_model_manager
from api.schemas.response import ErrorResponse, ModelInfoData, ModelInfoResponse
from churn_prediction.models.model_manager import ModelManager

router = APIRouter(prefix="/api/v1/model", tags=["Model"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Retrieve public metadata for the loaded churn model",
)
def get_model_info(
    model_manager: ModelManager = Depends(get_loaded_model_manager),
) -> ModelInfoResponse:
    """Expose public-safe metadata, feature count, and approved thresholds."""
    info = model_manager.get_public_metadata()
    return ModelInfoResponse(
        status_code=200,
        isSuccess=True,
        data=ModelInfoData(**info),
    )

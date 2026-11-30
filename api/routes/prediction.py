"""Single and batch customer churn prediction endpoints."""

import logging

from fastapi import APIRouter, Depends, Query

from api.dependencies import (
    get_api_logger,
    get_inference_service,
    get_loaded_model_manager,
)
from api.schemas.request import BatchPredictionRequest, CustomerFeaturesRequest
from api.schemas.response import (
    BatchPredictionData,
    BatchPredictionItem,
    BatchPredictionResponse,
    BatchSummary,
    ErrorResponse,
    SinglePredictionData,
    SinglePredictionResponse,
)
from churn_prediction.models.inference import ChurnInferenceService
from churn_prediction.models.model_manager import ModelManager

router = APIRouter(prefix="/api/v1", tags=["Prediction"])


class BatchSizeExceededError(ValueError):
    """Raised when a batch request exceeds the configured maximum batch size."""


@router.post(
    "/predict",
    response_model=SinglePredictionResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Predict churn probability and risk category for a single customer",
)
def predict_single(
    payload: CustomerFeaturesRequest,
    threshold: float | None = Query(
        default=None,
        description="Optional classification threshold (0.31, 0.50, or 0.26). Defaults to 0.31.",
    ),
    inference_service: ChurnInferenceService = Depends(get_inference_service),
    logger: logging.Logger = Depends(get_api_logger),
) -> SinglePredictionResponse:
    """Validate one customer record and score it with the frozen churn model."""
    result = inference_service.predict_single(
        payload.model_dump(),
        threshold=threshold,
    )
    logger.info(
        "Single prediction completed",
        extra={
            "threshold": result.threshold,
            "predicted_class": result.predicted_class,
            "risk_category": result.risk_category,
        },
    )
    return SinglePredictionResponse(
        status_code=200,
        isSuccess=True,
        data=SinglePredictionData(
            churn_probability=result.churn_probability,
            predicted_class=result.predicted_class,  # type: ignore[arg-type]
            risk_category=result.risk_category,  # type: ignore[arg-type]
            threshold=result.threshold,
        ),
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Predict churn probabilities and risk categories for a batch of customers",
)
def predict_batch(
    payload: BatchPredictionRequest,
    threshold: float | None = Query(
        default=None,
        description="Optional classification threshold (0.31, 0.50, or 0.26). Defaults to 0.31.",
    ),
    model_manager: ModelManager = Depends(get_loaded_model_manager),
    inference_service: ChurnInferenceService = Depends(get_inference_service),
    logger: logging.Logger = Depends(get_api_logger),
) -> BatchPredictionResponse:
    """Validate and score a batch of customer records in a single vectorized call."""
    max_batch = model_manager.metadata.max_batch_size
    if len(payload.records) > max_batch:
        raise BatchSizeExceededError(
            f"Batch size {len(payload.records)} exceeds maximum allowed size of {max_batch}."
        )

    results = inference_service.predict_batch(
        [rec.model_dump() for rec in payload.records],
        threshold=threshold,
    )

    risk_counts = {"High": 0, "Moderate": 0, "Low": 0}
    churn_count = 0
    items: list[BatchPredictionItem] = []

    for idx, res in enumerate(results):
        churn_count += res.predicted_class
        risk_counts[res.risk_category] += 1
        items.append(
            BatchPredictionItem(
                index=idx,
                churn_probability=res.churn_probability,
                predicted_class=res.predicted_class,  # type: ignore[arg-type]
                risk_category=res.risk_category,  # type: ignore[arg-type]
                threshold=res.threshold,
            )
        )

    applied_threshold = results[0].threshold
    logger.info(
        "Batch prediction completed",
        extra={
            "batch_count": len(items),
            "threshold": applied_threshold,
            "predicted_churn_count": churn_count,
            "risk_category_counts": risk_counts,
        },
    )

    return BatchPredictionResponse(
        status_code=200,
        isSuccess=True,
        data=BatchPredictionData(
            count=len(items),
            threshold=applied_threshold,
            summary=BatchSummary(
                predicted_churn_count=churn_count,
                risk_category_counts=risk_counts,  # type: ignore[arg-type]
            ),
            predictions=items,
        ),
    )

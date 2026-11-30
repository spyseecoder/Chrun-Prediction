"""SHAP explanation endpoint for single-customer churn predictions."""

import logging

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_api_logger, get_inference_service
from api.schemas.request import CustomerFeaturesRequest
from api.schemas.response import (
    ErrorResponse,
    ExplainPredictionData,
    ExplainPredictionResponse,
    ExplanationDetails,
    ExplanationFeatureContribution,
    SinglePredictionData,
)
from churn_prediction.models.inference import ChurnInferenceService

router = APIRouter(prefix="/api/v1", tags=["Explainability"])


@router.post(
    "/explain",
    response_model=ExplainPredictionResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Predict churn and compute top raw-margin TreeSHAP feature contributions",
)
def explain_prediction(
    payload: CustomerFeaturesRequest,
    threshold: float | None = Query(
        default=None,
        description="Optional classification threshold (0.31, 0.50, or 0.26). Defaults to 0.31.",
    ),
    top_k: int | None = Query(
        default=None,
        description="Number of top contributing original features to return (1..19). Defaults to 8.",
    ),
    inference_service: ChurnInferenceService = Depends(get_inference_service),
    logger: logging.Logger = Depends(get_api_logger),
) -> ExplainPredictionResponse:
    """Return calibrated churn prediction and aggregated raw-margin SHAP contributions."""
    result = inference_service.explain_single(
        payload.model_dump(),
        threshold=threshold,
        top_k=top_k,
    )
    logger.info(
        "Explanation completed",
        extra={
            "threshold": result.prediction.threshold,
            "predicted_class": result.prediction.predicted_class,
            "risk_category": result.prediction.risk_category,
            "top_k": len(result.top_features),
        },
    )
    return ExplainPredictionResponse(
        status_code=200,
        isSuccess=True,
        data=ExplainPredictionData(
            prediction=SinglePredictionData(
                churn_probability=result.prediction.churn_probability,
                predicted_class=result.prediction.predicted_class,  # type: ignore[arg-type]
                risk_category=result.prediction.risk_category,  # type: ignore[arg-type]
                threshold=result.prediction.threshold,
            ),
            explanation=ExplanationDetails(
                method=result.method,  # type: ignore[arg-type]
                output_space=result.output_space,  # type: ignore[arg-type]
                calibrated_probability_explanation=result.calibrated_probability_explanation,  # type: ignore[arg-type]
                explanation_scope=result.explanation_scope,
                base_log_odds=result.base_log_odds,
                total_raw_log_odds=result.total_raw_log_odds,
                top_features=[
                    ExplanationFeatureContribution(
                        feature=feat.feature,
                        contribution=feat.contribution,
                        direction=feat.direction,  # type: ignore[arg-type]
                    )
                    for feat in result.top_features
                ],
            ),
        ),
    )

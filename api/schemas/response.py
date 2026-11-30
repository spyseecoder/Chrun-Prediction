"""Pydantic response schemas enforcing unified success and error envelopes."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthData(BaseModel):
    """Service health and model load status."""

    api_status: Literal["ok"]
    model_loaded: bool
    service_status: Literal["healthy", "degraded"]


class HealthResponse(BaseModel):
    """Standard envelope for health checks."""

    status_code: int = 200
    isSuccess: Literal[True] = True
    data: HealthData


class ModelInfoData(BaseModel):
    """Public-safe metadata about the loaded churn model."""

    model_name: str
    model_type: str
    calibration_method: str
    artifact_id: str
    expected_feature_count: int
    expected_features: list[str]
    categorical_vocabularies: dict[str, list[str]]
    primary_threshold: float
    supported_thresholds: list[float]


class ModelInfoResponse(BaseModel):
    """Standard envelope for model metadata."""

    status_code: int = 200
    isSuccess: Literal[True] = True
    data: ModelInfoData


class SinglePredictionData(BaseModel):
    """Prediction payload for a single customer."""

    churn_probability: float = Field(ge=0.0, le=1.0)
    predicted_class: Literal[0, 1]
    risk_category: Literal["Low", "Moderate", "High"]
    threshold: float


class SinglePredictionResponse(BaseModel):
    """Standard envelope for single-customer prediction."""

    status_code: int = 200
    isSuccess: Literal[True] = True
    data: SinglePredictionData


class BatchPredictionItem(BaseModel):
    """Single item inside a batch prediction response preserving input index."""

    index: int = Field(ge=0)
    churn_probability: float = Field(ge=0.0, le=1.0)
    predicted_class: Literal[0, 1]
    risk_category: Literal["Low", "Moderate", "High"]
    threshold: float


class BatchSummary(BaseModel):
    """Aggregate summary counts across a scored batch."""

    predicted_churn_count: int = Field(ge=0)
    risk_category_counts: dict[Literal["High", "Moderate", "Low"], int]


class BatchPredictionData(BaseModel):
    """Batch prediction payload preserving input ordering."""

    count: int = Field(ge=1)
    threshold: float
    summary: BatchSummary
    predictions: list[BatchPredictionItem]


class BatchPredictionResponse(BaseModel):
    """Standard envelope for batch prediction."""

    status_code: int = 200
    isSuccess: Literal[True] = True
    data: BatchPredictionData


class ExplanationFeatureContribution(BaseModel):
    """Single aggregated original-feature SHAP contribution."""

    feature: str
    contribution: float
    direction: Literal["increases_churn_score", "decreases_churn_score", "neutral"]


class ExplanationDetails(BaseModel):
    """SHAP TreeExplainer output explicitly scoped to raw XGBoost log-odds."""

    method: Literal["TreeSHAP"]
    output_space: Literal["raw_log_odds"]
    calibrated_probability_explanation: Literal[False] = False
    explanation_scope: str
    base_log_odds: float
    total_raw_log_odds: float
    top_features: list[ExplanationFeatureContribution]


class ExplainPredictionData(BaseModel):
    """Combined prediction and raw-margin SHAP explanation payload."""

    prediction: SinglePredictionData
    explanation: ExplanationDetails


class ExplainPredictionResponse(BaseModel):
    """Standard envelope for single-customer prediction explanation."""

    status_code: int = 200
    isSuccess: Literal[True] = True
    data: ExplainPredictionData


class ErrorDetail(BaseModel):
    """Structured error body without internal exception details or paths."""

    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Standard envelope for all client and server error responses."""

    status_code: int
    isSuccess: Literal[False] = False
    error: ErrorDetail

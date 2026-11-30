"""Framework-independent inference service for churn prediction."""

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from churn_prediction.explainability.shap_analysis import (
    EnsembleTreeExplainerContext,
    build_ensemble_tree_explainers,
    compute_ensemble_tree_shap,
)
from churn_prediction.models.model_manager import ModelManager, ModelMetadata

EXPLANATION_SCOPE_NOTE = (
    "Underlying XGBoost raw-margin feature contributions; "
    "not direct explanations of isotonic-calibrated probabilities."
)


class InferenceValidationError(ValueError):
    """Raised when customer input records or threshold values fail contract validation."""


class PredictionExecutionError(RuntimeError):
    """Raised when the loaded model fails during probability scoring."""


@dataclass(frozen=True)
class PredictionResult:
    """Single-customer churn prediction output."""

    churn_probability: float
    predicted_class: int
    risk_category: str
    threshold: float


@dataclass(frozen=True)
class FeatureContribution:
    """Single aggregated original-feature SHAP contribution."""

    feature: str
    contribution: float
    direction: str


@dataclass(frozen=True)
class ExplanationResult:
    """Single-customer prediction paired with raw-margin TreeSHAP explanations."""

    prediction: PredictionResult
    method: str
    output_space: str
    calibrated_probability_explanation: bool
    explanation_scope: str
    base_log_odds: float
    total_raw_log_odds: float
    top_features: tuple[FeatureContribution, ...]


class ChurnInferenceService:
    """Framework-agnostic service wrapping validated DataFrame preparation and scoring."""

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager
        self._explainer_context: EnsembleTreeExplainerContext | None = None

    def init_explainer(self) -> EnsembleTreeExplainerContext:
        """Initialize and cache reusable fold TreeExplainer objects once."""
        if self._explainer_context is None:
            self._explainer_context = build_ensemble_tree_explainers(self._model_manager.model)
        return self._explainer_context

    def resolve_threshold(self, threshold: float | None, meta: ModelMetadata) -> float:
        """Validate and resolve the classification threshold against approved values."""
        chosen = meta.primary_threshold if threshold is None else float(threshold)
        if not any(math.isclose(chosen, allowed, rel_tol=0.0, abs_tol=1e-9) for allowed in meta.supported_thresholds):
            allowed_str = ", ".join(f"{t:.2f}" for t in meta.supported_thresholds)
            raise InferenceValidationError(
                f"Unsupported threshold '{chosen}'. Allowed thresholds: {allowed_str}."
            )
        for allowed in meta.supported_thresholds:
            if math.isclose(chosen, allowed, rel_tol=0.0, abs_tol=1e-9):
                return allowed
        return chosen  # pragma: no cover

    def classify_risk_category(self, probability: float, meta: ModelMetadata) -> str:
        """Assign risk category from configured probability boundaries."""
        if probability >= meta.risk_high_min:
            return meta.risk_labels["high"]
        if probability >= meta.risk_moderate_min:
            return meta.risk_labels["moderate"]
        return meta.risk_labels["low"]

    def _validate_single_record(
        self,
        record: Mapping[str, Any],
        meta: ModelMetadata,
        row_index: int | None = None,
    ) -> dict[str, Any]:
        """Validate one customer record against exact model features and vocabularies."""
        prefix = f"Record {row_index}: " if row_index is not None else ""
        if not isinstance(record, Mapping):
            raise InferenceValidationError(f"{prefix}Record must be a mapping.")

        expected_set = set(meta.expected_features)
        provided_set = set(record.keys())
        missing = sorted(expected_set - provided_set)
        extra = sorted(provided_set - expected_set)
        if missing:
            raise InferenceValidationError(f"{prefix}Missing required fields: {missing}.")
        if extra:
            raise InferenceValidationError(f"{prefix}Unexpected fields provided: {extra}.")

        cleaned: dict[str, Any] = {}

        # Validate SeniorCitizen (strictly 0 or 1, rejecting booleans)
        senior = record["SeniorCitizen"]
        if isinstance(senior, bool) or not isinstance(senior, (int, np.integer)) or int(senior) not in (0, 1):
            raise InferenceValidationError(f"{prefix}'SeniorCitizen' must be 0 or 1.")
        cleaned["SeniorCitizen"] = int(senior)

        # Validate tenure (non-negative integer)
        tenure = record["tenure"]
        if isinstance(tenure, bool) or not isinstance(tenure, (int, np.integer)) or int(tenure) < 0:
            raise InferenceValidationError(f"{prefix}'tenure' must be a non-negative integer.")
        cleaned["tenure"] = int(tenure)

        # Validate MonthlyCharges (finite > 0)
        monthly = record["MonthlyCharges"]
        if isinstance(monthly, bool) or not isinstance(monthly, (int, float, np.number)) or not math.isfinite(float(monthly)) or float(monthly) <= 0.0:
            raise InferenceValidationError(f"{prefix}'MonthlyCharges' must be a finite number greater than 0.")
        cleaned["MonthlyCharges"] = float(monthly)

        # Validate TotalCharges (blank/None allowed ONLY when tenure == 0, matching preprocessing parity)
        total = record["TotalCharges"]
        if total is None or (isinstance(total, str) and total.strip() == ""):
            if cleaned["tenure"] != 0:
                raise InferenceValidationError(
                    f"{prefix}'TotalCharges' cannot be blank or null when 'tenure' > 0."
                )
            cleaned["TotalCharges"] = 0.0
        elif isinstance(total, bool) or not isinstance(total, (int, float, np.number)) or not math.isfinite(float(total)) or float(total) < 0.0:
            raise InferenceValidationError(f"{prefix}'TotalCharges' must be a non-negative finite number.")
        else:
            cleaned["TotalCharges"] = float(total)

        # Validate categorical fields strictly against fitted model vocabularies
        for col, allowed_cats in meta.categorical_vocabularies.items():
            val = record[col]
            if not isinstance(val, str) or val not in allowed_cats:
                raise InferenceValidationError(
                    f"{prefix}Invalid value for '{col}'. Allowed values: {list(allowed_cats)}."
                )
            cleaned[col] = val

        return {col: cleaned[col] for col in meta.expected_features}

    def validate_and_build_dataframe(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> pd.DataFrame:
        """Validate a sequence of customer records and build an ordered DataFrame."""
        meta = self._model_manager.metadata
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise InferenceValidationError("Batch input must be a sequence of customer records.")
        if len(records) == 0:
            raise InferenceValidationError("Batch input must contain at least one customer record.")
        if len(records) > meta.max_batch_size:
            raise InferenceValidationError(
                f"Batch size {len(records)} exceeds maximum allowed size of {meta.max_batch_size}."
            )

        validated_rows = [
            self._validate_single_record(rec, meta, row_index=idx)
            for idx, rec in enumerate(records)
        ]
        return pd.DataFrame(validated_rows, columns=list(meta.expected_features))

    def _score_dataframe(
        self,
        input_df: pd.DataFrame,
        active_threshold: float,
        meta: ModelMetadata,
    ) -> list[PredictionResult]:
        """Run vectorized predict_proba on a validated feature DataFrame."""
        try:
            probs = np.asarray(self._model_manager.model.predict_proba(input_df)[:, 1], dtype=float)
        except Exception as exc:
            raise PredictionExecutionError("Model inference failed during probability scoring.") from exc

        if probs.shape != (len(input_df),) or not np.isfinite(probs).all():
            raise PredictionExecutionError("Model returned invalid probability shape or non-finite values.")

        results: list[PredictionResult] = []
        for raw_prob in probs:
            prob = float(np.clip(raw_prob, 0.0, 1.0))
            results.append(
                PredictionResult(
                    churn_probability=round(prob, 6),
                    predicted_class=int(prob >= active_threshold),
                    risk_category=self.classify_risk_category(prob, meta),
                    threshold=active_threshold,
                )
            )
        return results

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        threshold: float | None = None,
    ) -> list[PredictionResult]:
        """Score a batch of customer records in a single vectorized model call."""
        meta = self._model_manager.metadata
        active_threshold = self.resolve_threshold(threshold, meta)
        input_df = self.validate_and_build_dataframe(records)
        return self._score_dataframe(input_df, active_threshold, meta)

    def predict_single(
        self,
        record: Mapping[str, Any],
        threshold: float | None = None,
    ) -> PredictionResult:
        """Score a single customer record."""
        meta = self._model_manager.metadata
        active_threshold = self.resolve_threshold(threshold, meta)
        cleaned = self._validate_single_record(record, meta)
        input_df = pd.DataFrame([cleaned], columns=list(meta.expected_features))
        return self._score_dataframe(input_df, active_threshold, meta)[0]

    def explain_single(
        self,
        record: Mapping[str, Any],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> ExplanationResult:
        """Score one customer record and compute raw-margin TreeSHAP feature contributions."""
        meta = self._model_manager.metadata
        active_threshold = self.resolve_threshold(threshold, meta)
        k = meta.explain_top_k_default if top_k is None else int(top_k)
        if k < 1 or k > meta.explain_top_k_max:
            raise InferenceValidationError(
                f"top_k must be between 1 and {meta.explain_top_k_max}, got {k}."
            )

        cleaned = self._validate_single_record(record, meta)
        input_df = pd.DataFrame([cleaned], columns=list(meta.expected_features))
        prediction = self._score_dataframe(input_df, active_threshold, meta)[0]

        try:
            ctx = self.init_explainer()
            shap_res = compute_ensemble_tree_shap(
                calibrated_model=self._model_manager.model,
                X_raw=input_df,
                explainer_context=ctx,
            )
        except Exception as exc:
            raise PredictionExecutionError("SHAP explanation computation failed.") from exc

        agg_row = shap_res.aggregated_shap_values[0]
        order = np.argsort(np.abs(agg_row))[::-1][:k]

        top_features: list[FeatureContribution] = []
        for idx in order:
            contrib = float(agg_row[idx])
            if contrib > 0.0:
                direction = "increases_churn_score"
            elif contrib < 0.0:
                direction = "decreases_churn_score"
            else:
                direction = "neutral"
            top_features.append(
                FeatureContribution(
                    feature=shap_res.original_feature_names[idx],
                    contribution=round(contrib, 6),
                    direction=direction,
                )
            )

        total_margin = float(shap_res.expected_base_value + agg_row.sum())
        return ExplanationResult(
            prediction=prediction,
            method="TreeSHAP",
            output_space="raw_log_odds",
            calibrated_probability_explanation=False,
            explanation_scope=EXPLANATION_SCOPE_NOTE,
            base_log_odds=round(float(shap_res.expected_base_value), 6),
            total_raw_log_odds=round(total_margin, 6),
            top_features=tuple(top_features),
        )

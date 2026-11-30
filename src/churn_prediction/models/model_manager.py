"""Dedicated model manager for loading and validating the frozen churn model."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


class ModelLoadError(RuntimeError):
    """Raised when the frozen model artifact cannot be loaded or validated."""


@dataclass(frozen=True)
class ModelMetadata:
    """Public-safe metadata describing the loaded model artifact and serving contract."""

    model_name: str
    model_type: str
    calibration_method: str
    artifact_sha256: str
    expected_feature_count: int
    expected_features: tuple[str, ...]
    categorical_vocabularies: dict[str, tuple[str, ...]]
    primary_threshold: float
    supported_thresholds: tuple[float, ...]
    risk_high_min: float
    risk_moderate_min: float
    risk_labels: dict[str, str]
    max_batch_size: int
    explain_top_k_default: int
    explain_top_k_max: int


def _extract_categorical_vocabularies(model: Any) -> dict[str, tuple[str, ...]]:
    """Extract OneHotEncoder category vocabularies from the fitted model pipeline."""
    pipeline = None
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        pipeline = model.calibrated_classifiers_[0].estimator
    elif hasattr(model, "named_steps"):
        pipeline = model

    if pipeline is None or not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps:
        raise ModelLoadError("Loaded model does not expose an inspectable preprocessing pipeline.")

    preprocessor = pipeline.named_steps["preprocessor"]
    vocabularies: dict[str, tuple[str, ...]] = {}
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "named_steps") and "encoder" in transformer.named_steps:
            encoder = transformer.named_steps["encoder"]
            for col_name, categories in zip(list(cols), encoder.categories_):
                vocabularies[str(col_name)] = tuple(str(cat) for cat in categories)
    return vocabularies


class ModelManager:
    """Lifecycle manager that loads and validates the frozen model artifact once."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._root = get_project_root(project_root)
        self._project_cfg = load_project_config(self._root)
        self._model_cfg = load_yaml_config(self._root / "config" / "model_config.yaml")
        self._model: Any = None
        self._metadata: ModelMetadata | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the model artifact is loaded and validated."""
        return self._model is not None and self._metadata is not None

    @property
    def model(self) -> Any:
        """Return the loaded model instance or raise ModelLoadError."""
        if not self.is_loaded:
            raise ModelLoadError("Model has not been loaded.")
        return self._model

    @property
    def metadata(self) -> ModelMetadata:
        """Return validated public model metadata or raise ModelLoadError."""
        if not self.is_loaded or self._metadata is None:
            raise ModelLoadError("Model metadata is unavailable because model is not loaded.")
        return self._metadata

    def load(self) -> ModelMetadata:
        """Load the frozen model artifact once and validate schema and capabilities."""
        if self.is_loaded and self._metadata is not None:
            return self._metadata

        serving_cfg = self._model_cfg["serving"]
        data_cfg = self._project_cfg["data"]
        models_dir = resolve_project_path(self._project_cfg["paths"]["models_dir"], self._root)

        model_path = models_dir / serving_cfg["model_filename"]
        config_path = models_dir / serving_cfg["model_config_filename"]

        if not model_path.is_file():
            raise ModelLoadError("Selected model artifact could not be located.")

        try:
            artifact_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
            loaded_model = joblib.load(model_path)
        except Exception as exc:
            raise ModelLoadError("Failed to deserialize the selected model artifact.") from exc

        if not hasattr(loaded_model, "predict_proba") or not hasattr(loaded_model, "feature_names_in_"):
            raise ModelLoadError("Loaded artifact lacks required predict_proba or feature_names_in_ interface.")

        expected_features = tuple(str(col) for col in loaded_model.feature_names_in_)
        forbidden = {data_cfg["id_column"], data_cfg["target_column"]}
        if forbidden.intersection(expected_features):
            raise ModelLoadError("Model feature schema unexpectedly includes identifier or target columns.")

        expected_predictors = {
            c for c in data_cfg["expected_columns"] if c not in forbidden
        }
        if set(expected_features) != expected_predictors:
            raise ModelLoadError("Model feature schema does not match configured dataset predictors.")

        vocabularies = _extract_categorical_vocabularies(loaded_model)

        saved_meta: dict[str, Any] = {}
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as handle:
                saved_meta = json.load(handle)

        risk_cfg = serving_cfg["risk_categories"]
        self._model = loaded_model
        self._metadata = ModelMetadata(
            model_name=str(saved_meta.get("selected_model", "xgboost")),
            model_type=type(loaded_model).__name__,
            calibration_method=str(saved_meta.get("selected_calibration_method", getattr(loaded_model, "method", "unknown"))),
            artifact_sha256=artifact_sha256,
            expected_feature_count=len(expected_features),
            expected_features=expected_features,
            categorical_vocabularies=vocabularies,
            primary_threshold=float(serving_cfg["default_threshold"]),
            supported_thresholds=tuple(float(t) for t in serving_cfg["allowed_thresholds"]),
            risk_high_min=float(risk_cfg["high_min"]),
            risk_moderate_min=float(risk_cfg["moderate_min"]),
            risk_labels={str(k): str(v) for k, v in risk_cfg["labels"].items()},
            max_batch_size=int(serving_cfg["max_batch_size"]),
            explain_top_k_default=int(serving_cfg["explain_top_k_default"]),
            explain_top_k_max=int(serving_cfg["explain_top_k_max"]),
        )
        return self._metadata

    def get_public_metadata(self) -> dict[str, Any]:
        """Return public-safe model metadata without exposing filesystem paths."""
        meta = self.metadata
        return {
            "model_name": meta.model_name,
            "model_type": meta.model_type,
            "calibration_method": meta.calibration_method,
            "artifact_id": meta.artifact_sha256[:16],
            "expected_feature_count": meta.expected_feature_count,
            "expected_features": list(meta.expected_features),
            "categorical_vocabularies": {
                col: list(cats) for col, cats in meta.categorical_vocabularies.items()
            },
            "primary_threshold": meta.primary_threshold,
            "supported_thresholds": list(meta.supported_thresholds),
        }

"""Baseline model definitions and leakage-safe pipeline builders."""

from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn_prediction.data.preprocessing import (
    FeatureGroups,
    build_preprocessing_pipeline,
)

ESTIMATOR_REGISTRY: dict[str, type[BaseEstimator]] = {
    "DummyClassifier": DummyClassifier,
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "XGBClassifier": XGBClassifier,
}


@dataclass(frozen=True)
class ModelSpec:
    """Configuration specification for a baseline or class-weighted model."""

    name: str
    class_name: str
    category: str
    scale_numerical: bool
    params: dict[str, Any]


def load_model_specs(model_cfg: dict[str, Any]) -> list[ModelSpec]:
    """Parse baseline and class-weighted model specifications from config."""
    models_section = model_cfg.get("baseline_models", {})
    if not models_section:
        raise ValueError("No 'baseline_models' section found in model_config.yaml.")

    specs: list[ModelSpec] = []
    for name, entry in models_section.items():
        class_name = entry["class_name"]
        if class_name not in ESTIMATOR_REGISTRY:
            raise ValueError(f"Unsupported estimator class '{class_name}' for model '{name}'.")

        specs.append(
            ModelSpec(
                name=name,
                class_name=class_name,
                category=entry.get("category", "baseline"),
                scale_numerical=bool(entry.get("scale_numerical", True)),
                params=dict(entry.get("params", {})),
            )
        )
    return specs


def create_estimator(spec: ModelSpec) -> BaseEstimator:
    """Instantiate an unfitted classifier from a ModelSpec."""
    estimator_cls = ESTIMATOR_REGISTRY[spec.class_name]
    return estimator_cls(**spec.params)


def build_model_pipeline(
    spec: ModelSpec,
    feature_groups: FeatureGroups,
    preprocessing_cfg: dict[str, Any],
) -> Pipeline:
    """Build an unfitted end-to-end Pipeline(preprocessor -> classifier).

    Keeping ColumnTransformer inside the Pipeline guarantees that imputation,
    scaling, and encoding parameters are fitted independently within each CV fold.
    """
    preprocessor = build_preprocessing_pipeline(
        feature_groups=feature_groups,
        preprocessing_cfg=preprocessing_cfg,
        scale_numerical=spec.scale_numerical,
    )
    estimator = create_estimator(spec)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )

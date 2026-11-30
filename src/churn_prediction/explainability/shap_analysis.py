"""SHAP TreeExplainer computation for the frozen calibrated XGBoost ensemble."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
import shap

from churn_prediction.explainability.feature_importance import (
    aggregate_shap_to_original_features,
    build_encoded_to_original_mapping,
    compute_global_shap_importance,
)


@dataclass(frozen=True)
class EnsembleTreeExplainerContext:
    """Reusable TreeExplainer objects and feature metadata for all ensemble folds."""

    fold_preprocessors: tuple[Any, ...]
    fold_classifiers: tuple[Any, ...]
    fold_explainers: tuple[shap.TreeExplainer, ...]
    fold_base_values: tuple[float, ...]
    encoded_feature_names: list[str]
    encoded_to_original: dict[str, str]
    expected_base_value: float


@dataclass(frozen=True)
class EnsembleShapResult:
    """Container holding ensemble-averaged raw-margin SHAP explanations."""

    encoded_shap_values: np.ndarray
    aggregated_shap_values: np.ndarray
    encoded_feature_matrix: np.ndarray
    encoded_feature_names: list[str]
    original_feature_names: list[str]
    encoded_to_original: dict[str, str]
    expected_base_value: float
    max_additivity_error: float
    global_encoded_importance: pd.DataFrame
    global_aggregated_importance: pd.DataFrame


def build_ensemble_tree_explainers(
    calibrated_model: CalibratedClassifierCV,
) -> EnsembleTreeExplainerContext:
    """Initialize one TreeExplainer per calibrated fold estimator without dataset scoring."""
    if not hasattr(calibrated_model, "calibrated_classifiers_") or not calibrated_model.calibrated_classifiers_:
        raise ValueError("Expected a fitted CalibratedClassifierCV with calibrated_classifiers_.")

    preprocessors: list[Any] = []
    classifiers: list[Any] = []
    explainers: list[shap.TreeExplainer] = []
    base_values: list[float] = []
    ref_encoded_names: list[str] | None = None
    ref_mapping: dict[str, str] | None = None

    for fold_wrapper in calibrated_model.calibrated_classifiers_:
        pipe = fold_wrapper.estimator
        preprocessor = pipe.named_steps["preprocessor"]
        xgb_clf = pipe.named_steps["classifier"]

        enc_names = list(preprocessor.get_feature_names_out())
        if ref_encoded_names is None:
            ref_encoded_names = enc_names
            ref_mapping = build_encoded_to_original_mapping(preprocessor)
        elif enc_names != ref_encoded_names:
            raise ValueError("Fold preprocessors produced inconsistent encoded feature orders.")

        explainer = shap.TreeExplainer(xgb_clf)
        # Warm up with one dummy row so shap==0.54.1 finalizes expected_value before read-only reuse
        _ = explainer.shap_values(np.zeros((1, len(enc_names)), dtype=float))
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

        preprocessors.append(preprocessor)
        classifiers.append(xgb_clf)
        explainers.append(explainer)
        base_values.append(base_val)

    assert ref_encoded_names is not None and ref_mapping is not None
    return EnsembleTreeExplainerContext(
        fold_preprocessors=tuple(preprocessors),
        fold_classifiers=tuple(classifiers),
        fold_explainers=tuple(explainers),
        fold_base_values=tuple(base_values),
        encoded_feature_names=ref_encoded_names,
        encoded_to_original=ref_mapping,
        expected_base_value=float(np.mean(base_values)),
    )


def compute_ensemble_tree_shap(
    calibrated_model: CalibratedClassifierCV,
    X_raw: pd.DataFrame,
    id_column: str = "customerID",
    explainer_context: EnsembleTreeExplainerContext | None = None,
) -> EnsembleShapResult:
    """Compute ensemble-averaged TreeExplainer SHAP values across CalibratedClassifierCV folds.

    Important calibration distinction:
    `CalibratedClassifierCV(method='isotonic')` wraps 5 fold-level `XGBClassifier`
    pipelines and passes each fold's uncalibrated probabilities through a non-parametric
    `IsotonicRegression` step function. `TreeExplainer` explains the underlying
    XGBoost ensemble's raw log-odds (margin) outputs—not directly the final
    isotonic-calibrated churn probabilities.
    """
    if id_column in X_raw.columns:
        raise ValueError(f"Identifier column '{id_column}' must not be present in model inputs.")

    ctx = explainer_context or build_ensemble_tree_explainers(calibrated_model)

    fold_shaps: list[np.ndarray] = []
    fold_encoded_matrices: list[np.ndarray] = []
    max_add_err = 0.0

    for preprocessor, xgb_clf, explainer, base_val in zip(
        ctx.fold_preprocessors,
        ctx.fold_classifiers,
        ctx.fold_explainers,
        ctx.fold_base_values,
    ):
        X_enc = np.asarray(preprocessor.transform(X_raw), dtype=float)
        sv = np.asarray(explainer.shap_values(X_enc), dtype=float)

        raw_margins = np.asarray(xgb_clf.predict(X_enc, output_margin=True), dtype=float)
        add_err = float(np.max(np.abs((sv.sum(axis=1) + base_val) - raw_margins)))
        max_add_err = max(max_add_err, add_err)

        fold_shaps.append(sv)
        fold_encoded_matrices.append(X_enc)

    mean_encoded_shap = np.mean(fold_shaps, axis=0)
    mean_encoded_matrix = np.mean(fold_encoded_matrices, axis=0)

    if not np.isfinite(mean_encoded_shap).all():
        raise ValueError("Computed SHAP values contain NaN or non-finite entries.")

    agg_shap, orig_names = aggregate_shap_to_original_features(
        shap_values=mean_encoded_shap,
        encoded_feature_names=ctx.encoded_feature_names,
        mapping=ctx.encoded_to_original,
        original_feature_order=list(X_raw.columns),
    )

    if not np.isfinite(agg_shap).all():
        raise ValueError("Aggregated SHAP values contain NaN or non-finite entries.")

    global_enc_df = compute_global_shap_importance(
        shap_values=mean_encoded_shap,
        feature_names=ctx.encoded_feature_names,
        feature_values=mean_encoded_matrix,
    )
    global_enc_df["original_feature"] = global_enc_df["feature"].map(ctx.encoded_to_original)

    global_agg_df = compute_global_shap_importance(
        shap_values=agg_shap,
        feature_names=orig_names,
        feature_values=None,
    )

    return EnsembleShapResult(
        encoded_shap_values=mean_encoded_shap,
        aggregated_shap_values=agg_shap,
        encoded_feature_matrix=mean_encoded_matrix,
        encoded_feature_names=ctx.encoded_feature_names,
        original_feature_names=orig_names,
        encoded_to_original=ctx.encoded_to_original,
        expected_base_value=ctx.expected_base_value,
        max_additivity_error=max_add_err,
        global_encoded_importance=global_enc_df,
        global_aggregated_importance=global_agg_df,
    )

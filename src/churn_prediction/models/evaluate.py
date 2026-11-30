"""Leakage-safe cross-validation evaluation utilities."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

METRIC_NAMES: tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
)


@dataclass(frozen=True)
class CVResult:
    """Structured cross-validation results for a single model pipeline."""

    model_name: str
    fold_metrics: list[dict[str, Any]]
    summary_metrics: dict[str, float]
    total_cv_duration_sec: float


def extract_positive_scores(estimator: Pipeline, X_val: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class probabilities or decision scores."""
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_val)
        return np.asarray(probs[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X_val), dtype=float)
    raise AttributeError(
        f"Estimator {type(estimator).__name__} exposes neither predict_proba nor decision_function."
    )


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Compute the full suite of binary classification and ranking metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def evaluate_pipeline_cv(
    pipeline: Pipeline,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    random_state: int,
    shuffle: bool = True,
) -> CVResult:
    """Run StratifiedKFold CV by cloning and fitting the full pipeline per fold."""
    skf = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )

    fold_records: list[dict[str, Any]] = []
    cv_start = perf_counter()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        fold_pipeline = clone(pipeline)
        fit_start = perf_counter()
        fold_pipeline.fit(X_fold_train, y_fold_train)
        fit_duration = perf_counter() - fit_start

        y_pred = fold_pipeline.predict(X_fold_val)
        y_score = extract_positive_scores(fold_pipeline, X_fold_val)
        metrics = compute_classification_metrics(y_fold_val, y_pred, y_score)

        fold_records.append(
            {
                "model_name": model_name,
                "fold": fold_idx,
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "fit_duration_sec": round(float(fit_duration), 4),
                **metrics,
            }
        )

    total_cv_duration = perf_counter() - cv_start
    folds_df = pd.DataFrame(fold_records)

    summary: dict[str, float] = {}
    for metric in METRIC_NAMES:
        summary[f"{metric}_mean"] = float(folds_df[metric].mean())
        summary[f"{metric}_std"] = float(folds_df[metric].std(ddof=1))
    summary["fit_duration_mean_sec"] = float(folds_df["fit_duration_sec"].mean())

    return CVResult(
        model_name=model_name,
        fold_metrics=fold_records,
        summary_metrics=summary,
        total_cv_duration_sec=round(float(total_cv_duration), 4),
    )

"""Probability calibration evaluation and leakage-safe calibration wrappers."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


def compute_calibration_errors(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n_total = len(y_t)
    if n_total == 0:
        raise ValueError("Cannot compute calibration error on empty predictions.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_rows: list[dict[str, Any]] = []

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)

        count = int(mask.sum())
        if count == 0:
            continue

        avg_conf = float(y_p[mask].mean())
        emp_freq = float(y_t[mask].mean())
        gap = abs(emp_freq - avg_conf)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        bin_rows.append(
            {
                "bin": idx + 1,
                "bin_low": round(float(low), 2),
                "bin_high": round(float(high), 2),
                "count": count,
                "mean_predicted_prob": avg_conf,
                "fraction_positives": emp_freq,
                "abs_gap": gap,
            }
        )

    return {
        "ece": float(ece),
        "mce": float(mce),
        "bin_stats": bin_rows,
    }


def evaluate_probability_calibration(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier score, log loss, ECE, MCE, ROC-AUC, and PR-AUC."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    cal_errs = compute_calibration_errors(y_t, y_p, n_bins=n_bins)

    return {
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "log_loss": float(log_loss(y_t, y_p)),
        "ece": float(cal_errs["ece"]),
        "mce": float(cal_errs["mce"]),
        "roc_auc": float(roc_auc_score(y_t, y_p)),
        "pr_auc": float(average_precision_score(y_t, y_p)),
    }


def build_calibrated_estimator(
    unfitted_pipeline: BaseEstimator,
    method: str,
    cv_folds: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> CalibratedClassifierCV:
    """Wrap an unfitted pipeline in a leakage-safe StratifiedKFold CalibratedClassifierCV."""
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError(f"Unsupported calibration method '{method}'. Expected 'sigmoid' or 'isotonic'.")

    inner_cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    return CalibratedClassifierCV(
        estimator=clone(unfitted_pipeline),
        method=method,
        cv=inner_cv,
        n_jobs=n_jobs,
    )


def compare_oof_calibration(
    oof_df: pd.DataFrame,
    methods: list[str],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compare uncalibrated and calibrated OOF probability metrics across models."""
    rows: list[dict[str, Any]] = []
    prob_columns = ["prob_uncalibrated"] + [f"prob_{m}" for m in methods]

    for model_name, grp in oof_df.groupby("model_name", sort=False):
        y_true = grp["actual_churn"].to_numpy(dtype=int)
        for col in prob_columns:
            if col not in grp.columns:
                continue
            method_label = col.replace("prob_", "")
            metrics = evaluate_probability_calibration(y_true, grp[col].to_numpy(), n_bins=n_bins)
            rows.append(
                {
                    "model_name": model_name,
                    "calibration_method": method_label,
                    **{k: round(v, 5) for k, v in metrics.items()},
                }
            )

    return pd.DataFrame(rows).sort_values(["brier_score", "ece"]).reset_index(drop=True)


def get_calibration_curve_points(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reliability diagram coordinates using uniform probability bins."""
    prob_true, prob_pred = calibration_curve(
        np.asarray(y_true, dtype=int),
        np.asarray(y_prob, dtype=float),
        n_bins=n_bins,
        strategy="uniform",
    )
    return prob_true, prob_pred

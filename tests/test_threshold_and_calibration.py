"""Unit tests for nested CV OOF generation, threshold analysis, cost scenarios, and calibration."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.data.preprocessing import FeatureGroups
from churn_prediction.models.calibration import (
    compute_calibration_errors,
    evaluate_probability_calibration,
)
from churn_prediction.models.threshold import (
    compute_threshold_metrics,
    evaluate_cost_scenarios,
    evaluate_threshold_sweep,
    generate_threshold_grid,
    run_nested_cv_oof,
    summarize_optimal_thresholds,
)
from churn_prediction.models.tuning import load_tuning_specs
from churn_prediction.utils.config import get_project_root, load_project_config, load_yaml_config


def test_threshold_grid_and_metrics() -> None:
    """Verify threshold grid bounds and confusion-matrix metric calculations."""
    grid = generate_threshold_grid(0.10, 0.90, 0.01)
    assert len(grid) == 81
    assert np.isclose(grid[0], 0.10)
    assert np.isclose(grid[-1], 0.90)

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.2, 0.6, 0.4, 0.8])
    res = compute_threshold_metrics(y_true, y_prob, threshold=0.50)
    assert (res["tp"], res["fp"], res["tn"], res["fn"]) == (1, 1, 1, 1)
    assert np.isclose(res["precision"], 0.5)
    assert np.isclose(res["recall"], 0.5)
    assert np.isclose(res["specificity"], 0.5)
    assert np.isclose(res["fpr"], 0.5)
    assert np.isclose(res["fnr"], 0.5)


def test_threshold_sweep_and_cost_scenarios() -> None:
    """Verify optimal threshold extraction and cost sensitivity ordering."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85])
    grid = generate_threshold_grid(0.10, 0.90, 0.10)
    sweep = evaluate_threshold_sweep(y_true, y_prob, grid)
    sweep.insert(0, "model_name", "test_model")

    opt = summarize_optimal_thresholds(sweep, default_threshold=0.50)
    f1_row = opt[opt["criterion"] == "max_f1"].iloc[0]
    assert np.isclose(f1_row["f1"], 1.0)
    assert np.isclose(f1_row["threshold"], 0.50)

    scenarios = {
        "high_fn": {"description": "hyp", "fp_cost": 1.0, "fn_cost": 10.0, "tp_cost": 0.0},
        "high_fp": {"description": "hyp", "fp_cost": 10.0, "fn_cost": 1.0, "tp_cost": 0.0},
    }
    cost_df = evaluate_cost_scenarios(sweep, scenarios)
    best_high_fn = cost_df[cost_df["scenario"] == "high_fn"].sort_values("normalized_cost_per_customer").iloc[0]["threshold"]
    best_high_fp = cost_df[cost_df["scenario"] == "high_fp"].sort_values("normalized_cost_per_customer").iloc[0]["threshold"]
    assert best_high_fn <= best_high_fp


def test_calibration_metrics_well_calibrated_vs_overconfident() -> None:
    """Verify ECE and Brier score distinguish calibrated vs miscalibrated probabilities."""
    rng = np.random.default_rng(42)
    probs = rng.uniform(0.05, 0.95, size=500)
    y_true = rng.binomial(1, probs)

    cal_good = evaluate_probability_calibration(y_true, probs, n_bins=10)
    overconfident = np.where(probs > 0.5, 0.99, 0.01)
    cal_bad = evaluate_probability_calibration(y_true, overconfident, n_bins=10)

    assert cal_good["ece"] < cal_bad["ece"]
    assert cal_good["brier_score"] < cal_bad["brier_score"]
    errs = compute_calibration_errors(y_true, probs, n_bins=10)
    assert 0.0 <= errs["ece"] <= errs["mce"] <= 1.0


def test_nested_cv_oof_leakage_free_smoke() -> None:
    """Verify every observation gets exactly one OOF prediction from an unseen outer fold."""
    root = get_project_root()
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")
    lr_spec = [s for s in load_tuning_specs(model_cfg) if s.name == "logistic_regression"]

    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n),
            "cat_a": rng.choice(["A", "B"], size=n),
        }
    )
    y = pd.Series(([0, 0, 1] * 20)[:n])
    ids = pd.Series([f"ID-{i:03d}" for i in range(n)])
    groups = FeatureGroups(numerical=["num_a"], categorical=["cat_a"])

    outer_folds, summary, oof = run_nested_cv_oof(
        tuning_specs=lr_spec,
        feature_groups=groups,
        preprocessing_cfg=cfg["preprocessing"],
        X_train=X,
        y_train=y,
        train_ids=ids,
        id_column="customerID",
        outer_cv_folds=3,
        inner_cv_folds=2,
        cv_shuffle=True,
        random_state=42,
        n_iter=2,
        scoring="average_precision",
        n_jobs=1,
        calibration_methods=["sigmoid"],
        calibration_cv_folds=2,
    )

    assert len(outer_folds) == 3
    assert len(summary) == 1
    assert len(oof) == n
    assert oof["customerID"].nunique() == n
    assert {"prob_uncalibrated", "prob_sigmoid"}.issubset(oof.columns)
    assert oof[["prob_uncalibrated", "prob_sigmoid"]].notna().all().all()

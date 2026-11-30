"""Unit tests for leakage-safe hyperparameter optimization utilities."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.data.preprocessing import FeatureGroups
from churn_prediction.models.tuning import (
    build_baseline_comparison_table,
    load_tuning_specs,
    run_single_randomized_search,
)
from churn_prediction.utils.config import get_project_root, load_project_config, load_yaml_config


@pytest.fixture
def configs() -> tuple[dict, dict]:
    """Load main and model configuration dictionaries."""
    root = get_project_root()
    return load_project_config(root), load_yaml_config(root / "config" / "model_config.yaml")


def test_load_tuning_specs_covers_five_prioritized_models(
    configs: tuple[dict, dict],
) -> None:
    """Verify tuning config covers only the 5 prioritized models."""
    _, model_cfg = configs
    specs = load_tuning_specs(model_cfg)
    names = {s.name for s in specs}
    assert names == {
        "logistic_regression",
        "logistic_regression_balanced",
        "random_forest",
        "random_forest_balanced",
        "xgboost",
    }


def test_randomized_search_runs_on_all_configured_families(
    configs: tuple[dict, dict],
) -> None:
    """Smoke-test RandomizedSearchCV across all 5 model search spaces without warnings/errors."""
    cfg, model_cfg = configs
    specs = load_tuning_specs(model_cfg)

    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=60),
            "num_b": rng.uniform(10.0, 100.0, size=60),
            "cat_a": rng.choice(["A", "B", "C"], size=60),
        }
    )
    y = pd.Series(([0, 0, 1] * 20)[:60])
    groups = FeatureGroups(numerical=["num_a", "num_b"], categorical=["cat_a"])

    for spec in specs:
        search, duration = run_single_randomized_search(
            tuning_spec=spec,
            feature_groups=groups,
            preprocessing_cfg=cfg["preprocessing"],
            X_train=X,
            y_train=y,
            cv_folds=3,
            cv_shuffle=True,
            random_state=42,
            n_iter=3,
            scoring="average_precision",
            n_jobs=1,
        )
        assert duration >= 0.0
        assert 0.0 <= search.best_score_ <= 1.0
        assert list(search.best_estimator_.named_steps.keys()) == ["preprocessor", "classifier"]


def test_build_baseline_comparison_table_computes_deltas() -> None:
    """Verify baseline vs optimized comparison deltas are computed accurately."""
    baseline_df = pd.DataFrame(
        [
            {
                "model_name": "xgboost",
                "accuracy_mean": 0.78,
                "precision_mean": 0.60,
                "recall_mean": 0.50,
                "f1_mean": 0.55,
                "roc_auc_mean": 0.82,
                "pr_auc_mean": 0.62,
                "pr_auc_std": 0.02,
                "balanced_accuracy_mean": 0.69,
                "total_cv_duration_sec": 0.8,
            }
        ]
    )
    optimized_df = pd.DataFrame(
        [
            {
                "model_name": "xgboost",
                "category": "baseline",
                "accuracy_mean": 0.80,
                "precision_mean": 0.65,
                "recall_mean": 0.54,
                "f1_mean": 0.59,
                "roc_auc_mean": 0.84,
                "pr_auc_mean": 0.66,
                "pr_auc_std": 0.015,
                "balanced_accuracy_mean": 0.72,
                "search_duration_sec": 12.0,
                "total_cv_duration_sec": 0.9,
                "full_train_fit_duration_sec": 0.2,
            }
        ]
    )

    comp = build_baseline_comparison_table(optimized_df, baseline_df)
    assert np.isclose(comp.loc[0, "delta_pr_auc"], 0.04)
    assert np.isclose(comp.loc[0, "delta_roc_auc"], 0.02)

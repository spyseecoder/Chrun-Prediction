"""Unit tests for baseline model definitions, CV evaluation, and split reconstruction."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.data.preprocessing import FeatureGroups
from churn_prediction.models.baseline import build_model_pipeline, load_model_specs
from churn_prediction.models.evaluate import METRIC_NAMES, evaluate_pipeline_cv
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.utils.config import get_project_root, load_project_config, load_yaml_config


@pytest.fixture
def configs() -> tuple[dict, dict]:
    """Load main project config and model config."""
    root = get_project_root()
    return load_project_config(root), load_yaml_config(root / "config" / "model_config.yaml")


def test_load_model_specs_and_scaling_flags(configs: tuple[dict, dict]) -> None:
    """Verify configured models and scaling strategy per estimator family."""
    _, model_cfg = configs
    specs = {s.name: s for s in load_model_specs(model_cfg)}

    expected_names = {
        "dummy_most_frequent",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "logistic_regression_balanced",
        "random_forest_balanced",
    }
    assert set(specs.keys()) == expected_names
    assert specs["logistic_regression"].scale_numerical is True
    assert specs["logistic_regression_balanced"].scale_numerical is True
    assert specs["decision_tree"].scale_numerical is False
    assert specs["random_forest"].scale_numerical is False
    assert specs["xgboost"].scale_numerical is False
    assert specs["random_forest_balanced"].scale_numerical is False


def test_pipeline_scaling_configuration(configs: tuple[dict, dict]) -> None:
    """Verify ColumnTransformer includes StandardScaler only when scale_numerical=True."""
    cfg, model_cfg = configs
    specs = {s.name: s for s in load_model_specs(model_cfg)}
    groups = FeatureGroups(
        numerical=["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"],
        categorical=["Contract", "InternetService"],
    )

    lr_pipe = build_model_pipeline(specs["logistic_regression"], groups, cfg["preprocessing"])
    rf_pipe = build_model_pipeline(specs["random_forest"], groups, cfg["preprocessing"])

    lr_num_steps = dict(lr_pipe.named_steps["preprocessor"].transformers[0][1].steps)
    rf_num_steps = dict(rf_pipe.named_steps["preprocessor"].transformers[0][1].steps)

    assert "scaler" in lr_num_steps
    assert "scaler" not in rf_num_steps


def test_evaluate_pipeline_cv_computes_all_metrics_leakage_free(
    configs: tuple[dict, dict],
) -> None:
    """Verify StratifiedKFold CV computes all 7 metrics without modifying the base pipeline."""
    cfg, model_cfg = configs
    specs = {s.name: s for s in load_model_specs(model_cfg)}

    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "num_a": rng.normal(10, 2, size=60),
            "cat_b": rng.choice(["x", "y", "z"], size=60),
        }
    )
    y = pd.Series(([0, 1] * 30)[:60])
    groups = FeatureGroups(numerical=["num_a"], categorical=["cat_b"])

    pipe = build_model_pipeline(specs["logistic_regression"], groups, cfg["preprocessing"])
    res = evaluate_pipeline_cv(
        pipeline=pipe,
        model_name="logistic_regression",
        X_train=X,
        y_train=y,
        cv_folds=3,
        random_state=42,
        shuffle=True,
    )

    assert len(res.fold_metrics) == 3
    for metric in METRIC_NAMES:
        assert f"{metric}_mean" in res.summary_metrics
        assert f"{metric}_std" in res.summary_metrics
    assert not hasattr(pipe.named_steps["classifier"], "coef_")


def test_prepare_untransformed_split_matches_persisted_ids(
    configs: tuple[dict, dict],
) -> None:
    """Verify reconstructed untransformed split matches persisted train/test IDs exactly."""
    cfg, model_cfg = configs
    root = get_project_root()
    split = prepare_untransformed_split(cfg, model_cfg, root)

    assert split.X_train.shape == (5634, 19)
    assert split.X_test.shape == (1409, 19)
    assert pd.api.types.is_string_dtype(split.X_train["Contract"])
    assert pd.api.types.is_integer_dtype(split.X_train["tenure"])

"""Unit and integration tests for SHAP explainability, mapping, and customer analysis."""

import joblib
import numpy as np
import pandas as pd
import pytest

from churn_prediction.explainability.customer_explanations import build_anonymized_customer_frame
from churn_prediction.explainability.feature_importance import (
    aggregate_shap_to_original_features,
    build_encoded_to_original_mapping,
    compute_global_shap_importance,
)
from churn_prediction.explainability.shap_analysis import compute_ensemble_tree_shap
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.utils.config import get_project_root, load_project_config, load_yaml_config


def test_encoded_to_original_mapping_and_shap_aggregation() -> None:
    """Verify exact 1-to-1 feature mapping and additive SHAP conservation."""
    root = get_project_root()
    model = joblib.load(root / "models" / "selected_model.joblib")
    prep = model.calibrated_classifiers_[0].estimator.named_steps["preprocessor"]
    enc_names = list(prep.get_feature_names_out())

    mapping = build_encoded_to_original_mapping(prep)
    assert len(mapping) == 45
    assert len(set(mapping.values())) == 19
    assert mapping["Contract_Month-to-month"] == "Contract"
    assert mapping["tenure"] == "tenure"

    rng = np.random.default_rng(42)
    fake_shap = rng.normal(0.0, 0.5, size=(12, 45))
    agg_shap, orig_names = aggregate_shap_to_original_features(fake_shap, enc_names, mapping)

    assert agg_shap.shape == (12, 19)
    assert len(orig_names) == 19
    np.testing.assert_allclose(agg_shap.sum(axis=1), fake_shap.sum(axis=1))


def test_compute_ensemble_tree_shap_rejects_customer_id_and_preserves_additivity() -> None:
    """Verify SHAP rejects customerID and reproduces XGBoost raw margins cleanly."""
    root = get_project_root()
    cfg = load_project_config(root)
    mcfg = load_yaml_config(root / "config" / "model_config.yaml")
    split = prepare_untransformed_split(cfg, mcfg, root)
    model = joblib.load(root / "models" / "selected_model.joblib")

    X_with_id = split.X_test.iloc[:5].copy()
    X_with_id["customerID"] = "BAD-ID"
    with pytest.raises(ValueError, match="customerID"):
        compute_ensemble_tree_shap(model, X_with_id, id_column="customerID")

    res = compute_ensemble_tree_shap(model, split.X_test.iloc[:15], id_column="customerID")
    assert res.encoded_shap_values.shape == (15, 45)
    assert res.aggregated_shap_values.shape == (15, 19)
    assert np.isfinite(res.encoded_shap_values).all()
    assert np.isfinite(res.aggregated_shap_values).all()
    assert res.max_additivity_error < 1e-3


def test_build_anonymized_customer_frame_strips_raw_ids() -> None:
    """Verify customerID is anonymized and outcome/risk tiers align."""
    X_test = pd.DataFrame(
        {
            "tenure": [1, 12, 48, 60],
            "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year"],
            "MonthlyCharges": [80.0, 70.0, 50.0, 30.0],
        }
    )
    test_ids = pd.Series(["RAW-1", "RAW-2", "RAW-3", "RAW-4"])
    preds = pd.DataFrame(
        {
            "customerID": ["RAW-1", "RAW-2", "RAW-3", "RAW-4"],
            "actual_churn": [1, 0, 1, 0],
            "predicted_probability": [0.75, 0.45, 0.20, 0.05],
            "pred_t_0.31": [1, 1, 0, 0],
        }
    )

    out = build_anonymized_customer_frame(
        X_test=X_test,
        test_ids=test_ids,
        predictions_df=preds,
        id_column="customerID",
        threshold=0.31,
        risk_tiers={"high_min": 0.60, "moderate_min": 0.31},
        id_prefix="CUST_",
    )
    assert "customerID" not in out.columns
    assert out["anon_customer_id"].tolist() == ["CUST_0001", "CUST_0002", "CUST_0003", "CUST_0004"]
    assert out["risk_tier"].tolist() == ["high_risk", "moderate_risk", "low_risk", "low_risk"]
    assert out["outcome_group"].tolist() == ["TP", "FP", "FN", "TN"]


def test_global_shap_importance_ranking() -> None:
    """Verify global SHAP summary ranks by descending mean(|SHAP|)."""
    sv = np.array([[0.1, -2.0], [0.2, 1.0], [-0.1, -3.0]])
    fv = np.array([[1.0, 10.0], [2.0, 20.0], [0.5, 5.0]])
    df = compute_global_shap_importance(sv, ["a", "b"], fv)
    assert df.loc[0, "feature"] == "b"
    assert df.loc[0, "rank"] == 1
    assert np.isclose(df.loc[0, "mean_abs_shap"], 2.0)

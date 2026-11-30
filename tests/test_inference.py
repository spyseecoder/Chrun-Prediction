"""Unit and integration tests for ModelManager and ChurnInferenceService."""

from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from churn_prediction.models.inference import (
    ChurnInferenceService,
    InferenceValidationError,
    PredictionExecutionError,
)
from churn_prediction.models.model_manager import ModelLoadError, ModelManager
from churn_prediction.utils.config import get_project_root


@pytest.fixture
def valid_customer_record() -> dict:
    """Return a valid 19-feature customer payload."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.1,
        "TotalCharges": 95.1,
    }


def _create_isolated_root(tmp_path: Path) -> Path:
    """Create a temporary project root containing config/ without copying raw data."""
    real_root = get_project_root()
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy(real_root / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    shutil.copy(real_root / "config" / "model_config.yaml", tmp_path / "config" / "model_config.yaml")
    return tmp_path


def test_model_manager_loads_frozen_artifact_and_metadata() -> None:
    """Verify ModelManager loads the frozen model once and hides paths."""
    manager = ModelManager()
    meta = manager.load()
    assert manager.is_loaded is True
    assert meta.model_name == "xgboost"
    assert meta.calibration_method == "isotonic"
    assert meta.expected_feature_count == 19
    assert "customerID" not in meta.expected_features
    assert "Churn" not in meta.expected_features

    public = manager.get_public_metadata()
    assert public["primary_threshold"] == 0.31
    assert set(public["supported_thresholds"]) == {0.31, 0.50, 0.26}
    assert "/" not in public["artifact_id"]


def test_model_manager_missing_artifact_raises(tmp_path: Path) -> None:
    """Verify missing model artifact raises ModelLoadError gracefully."""
    isolated = _create_isolated_root(tmp_path)
    manager = ModelManager(project_root=isolated)
    with pytest.raises(ModelLoadError, match="could not be located"):
        manager.load()


def test_model_manager_invalid_artifact_raises(tmp_path: Path) -> None:
    """Verify corrupt or incompatible model artifact raises ModelLoadError."""
    isolated = _create_isolated_root(tmp_path)
    bad_model_path = isolated / "models" / "selected_model.joblib"
    joblib.dump({"not_a_model": True}, bad_model_path)

    manager = ModelManager(project_root=isolated)
    with pytest.raises(ModelLoadError, match="lacks required"):
        manager.load()


def test_inference_service_feature_ordering_and_thresholds(valid_customer_record: dict) -> None:
    """Verify feature permutation invariance, [0, 1] probability, and threshold behavior."""
    manager = ModelManager()
    manager.load()
    service = ChurnInferenceService(manager)

    res_default = service.predict_single(valid_customer_record)
    reversed_record = {k: valid_customer_record[k] for k in reversed(list(valid_customer_record.keys()))}
    res_reversed = service.predict_single(reversed_record)

    assert 0.0 <= res_default.churn_probability <= 1.0
    assert res_default.churn_probability == res_reversed.churn_probability
    assert res_default.threshold == 0.31
    assert res_default.risk_category in {"Low", "Moderate", "High"}

    res_050 = service.predict_single(valid_customer_record, threshold=0.50)
    res_026 = service.predict_single(valid_customer_record, threshold=0.26)
    assert res_050.threshold == 0.50
    assert res_026.threshold == 0.26
    assert res_050.churn_probability == res_default.churn_probability


def test_inference_service_total_charges_zero_tenure_parity(valid_customer_record: dict) -> None:
    """Verify blank/null TotalCharges is permitted only when tenure == 0."""
    manager = ModelManager()
    manager.load()
    service = ChurnInferenceService(manager)

    zero_tenure = {**valid_customer_record, "tenure": 0, "TotalCharges": " "}
    res = service.predict_single(zero_tenure)
    assert 0.0 <= res.churn_probability <= 1.0

    bad_nonzero = {**valid_customer_record, "tenure": 5, "TotalCharges": " "}
    with pytest.raises(InferenceValidationError, match="tenure"):
        service.predict_single(bad_nonzero)


def test_inference_service_rejects_invalid_inputs(valid_customer_record: dict) -> None:
    """Verify invalid categories, extra customerID, missing fields, and invalid thresholds fail."""
    manager = ModelManager()
    manager.load()
    service = ChurnInferenceService(manager)

    with pytest.raises(InferenceValidationError, match="Invalid value"):
        service.predict_single({**valid_customer_record, "Contract": "Five year"})

    with pytest.raises(InferenceValidationError, match="Unexpected fields"):
        service.predict_single({**valid_customer_record, "customerID": "1234-ABCDE"})

    missing = dict(valid_customer_record)
    missing.pop("Contract")
    with pytest.raises(InferenceValidationError, match="Missing required fields"):
        service.predict_single(missing)

    with pytest.raises(InferenceValidationError, match="Unsupported threshold"):
        service.predict_single(valid_customer_record, threshold=0.45)


def test_inference_service_batch_order_and_execution_error(valid_customer_record: dict) -> None:
    """Verify batch scoring preserves input order and handles model errors cleanly."""
    manager = ModelManager()
    manager.load()
    service = ChurnInferenceService(manager)

    low_risk = {
        **valid_customer_record,
        "tenure": 72,
        "Contract": "Two year",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "MonthlyCharges": 24.25,
        "TotalCharges": 1784.5,
    }
    batch = [valid_customer_record, low_risk]
    results = service.predict_batch(batch)
    assert len(results) == 2
    assert results[0].churn_probability > results[1].churn_probability
    assert results[0].risk_category == "High"
    assert results[1].risk_category == "Low"

    # Verify parity with saved test_predictions.csv on a real sample
    root = get_project_root()
    raw_df = pd.read_csv(root / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    preds_df = pd.read_csv(root / "reports" / "evaluation" / "final_test_results" / "test_predictions.csv")
    sample_row = raw_df[raw_df["customerID"] == preds_df.loc[0, "customerID"]].drop(columns=["customerID", "Churn"]).iloc[0].to_dict()
    sample_row["TotalCharges"] = float(sample_row["TotalCharges"])
    scored = service.predict_single(sample_row, threshold=0.31)
    assert np.isclose(scored.churn_probability, preds_df.loc[0, "predicted_probability"], atol=1e-5)

    # Simulate PredictionExecutionError cleanly without mutating frozen model
    class BrokenManager:
        metadata = manager.metadata

        class model:
            @staticmethod
            def predict_proba(_df: pd.DataFrame) -> np.ndarray:
                raise RuntimeError("boom")

    broken_service = ChurnInferenceService(BrokenManager())  # type: ignore[arg-type]
    with pytest.raises(PredictionExecutionError):
        broken_service.predict_single(valid_customer_record)


def test_inference_service_explain_single_consistency_and_additivity(valid_customer_record: dict) -> None:
    """Verify explain_single matches predict_single and produces finite, additive original-feature SHAP."""
    manager = ModelManager()
    manager.load()
    service = ChurnInferenceService(manager)
    service.init_explainer()

    for thresh in (0.31, 0.50, 0.26):
        pred = service.predict_single(valid_customer_record, threshold=thresh)
        exp = service.explain_single(valid_customer_record, threshold=thresh, top_k=19)
        assert exp.prediction == pred
        assert exp.method == "TreeSHAP"
        assert exp.output_space == "raw_log_odds"
        assert exp.calibrated_probability_explanation is False
        assert "not direct explanations of isotonic-calibrated probabilities" in exp.explanation_scope
        assert len(exp.top_features) == 19
        assert {f.feature for f in exp.top_features} == set(manager.metadata.expected_features)

        for feat in exp.top_features:
            assert np.isfinite(feat.contribution)
            if feat.contribution > 0:
                assert feat.direction == "increases_churn_score"
            elif feat.contribution < 0:
                assert feat.direction == "decreases_churn_score"
            else:
                assert feat.direction == "neutral"

        contrib_sum = sum(f.contribution for f in exp.top_features)
        assert np.isclose(exp.base_log_odds + contrib_sum, exp.total_raw_log_odds, atol=1e-4)

    with pytest.raises(InferenceValidationError, match="top_k"):
        service.explain_single(valid_customer_record, top_k=25)

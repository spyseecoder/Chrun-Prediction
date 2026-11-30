"""Tests for Customer Prediction, Explainability, session state, and visualizations."""

import httpx
import joblib
import numpy as np
import pytest

from dashboard.api_client import ChurnApiClient
from dashboard.components.charts import (
    build_probability_gauge_chart,
    build_shap_contribution_chart,
)
from dashboard.pages.customer_prediction import validate_customer_form_inputs
from dashboard.pages.prediction_explanation import parse_explanation_features
from dashboard.state import (
    STATE_EXPLANATION_RESULT,
    STATE_FORM_VALUES,
    STATE_PREDICTION_RESULT,
    STATE_SUBMITTED_PAYLOAD,
    STATE_SUBMITTED_THRESHOLD,
    initialize_prediction_state,
    invalidate_stale_results,
    reset_prediction_state,
    store_explanation_result,
    store_prediction_result,
)
from churn_prediction.models.model_manager import ModelManager


@pytest.fixture
def authoritative_schema() -> tuple[list[str], dict[str, list[str]]]:
    """Retrieve authoritative 19 features and 15 vocabularies via ModelManager metadata."""
    manager = ModelManager()
    manager.load()
    info = manager.get_public_metadata()
    return list(info["expected_features"]), dict(info["categorical_vocabularies"])


@pytest.fixture
def valid_inputs() -> dict:
    """Return a valid 19-feature customer dictionary."""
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


def test_validate_customer_form_inputs_valid_and_invalid(
    authoritative_schema: tuple[list[str], dict[str, list[str]]],
    valid_inputs: dict,
) -> None:
    """Verify exact 19-feature validation, TotalCharges rule, and invalid rejections."""
    features, vocabs = authoritative_schema
    assert len(features) == 19
    assert len(vocabs) == 15

    payload, errors = validate_customer_form_inputs(valid_inputs, features, vocabs)
    assert errors == []
    assert payload is not None
    assert list(payload.keys()) == features

    # Blank TotalCharges allowed when tenure == 0
    zero_ten = {**valid_inputs, "tenure": 0, "TotalCharges": None}
    payload_zt, errors_zt = validate_customer_form_inputs(zero_ten, features, vocabs)
    assert errors_zt == []
    assert payload_zt is not None and payload_zt["TotalCharges"] is None

    # Missing TotalCharges rejected when tenure > 0
    bad_tc = {**valid_inputs, "tenure": 5, "TotalCharges": None}
    _, errs_tc = validate_customer_form_inputs(bad_tc, features, vocabs)
    assert any("TotalCharges" in e for e in errs_tc)

    # Invalid category and missing field rejected
    bad_cat = {**valid_inputs, "Contract": "Five year"}
    _, errs_cat = validate_customer_form_inputs(bad_cat, features, vocabs)
    assert any("Contract" in e for e in errs_cat)

    missing = dict(valid_inputs)
    missing.pop("gender")
    _, errs_miss = validate_customer_form_inputs(missing, features, vocabs)
    assert any("gender" in e for e in errs_miss)


def test_api_client_predict_and_explain_success_and_failures(valid_inputs: dict) -> None:
    """Verify mocked /predict and /explain requests, envelopes, and error handling."""
    def success_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/predict":
            t = float(request.url.params.get("threshold", "0.31"))
            return httpx.Response(
                200,
                json={
                    "status_code": 200,
                    "isSuccess": True,
                    "data": {
                        "churn_probability": 0.84,
                        "predicted_class": 1 if 0.84 >= t else 0,
                        "risk_category": "High",
                        "threshold": t,
                    },
                },
            )
        if request.url.path == "/api/v1/explain":
            t = float(request.url.params.get("threshold", "0.31"))
            return httpx.Response(
                200,
                json={
                    "status_code": 200,
                    "isSuccess": True,
                    "data": {
                        "prediction": {
                            "churn_probability": 0.84,
                            "predicted_class": 1,
                            "risk_category": "High",
                            "threshold": t,
                        },
                        "explanation": {
                            "method": "TreeSHAP",
                            "output_space": "raw_log_odds",
                            "calibrated_probability_explanation": False,
                            "explanation_scope": "Underlying XGBoost raw-margin feature contributions; not direct explanations of isotonic-calibrated probabilities.",
                            "base_log_odds": 0.0458,
                            "total_raw_log_odds": 1.52,
                            "top_features": [
                                {"feature": "Contract", "contribution": 0.71, "direction": "increases_churn_score"},
                                {"feature": "OnlineBackup", "contribution": -0.14, "direction": "decreases_churn_score"},
                            ],
                        },
                    },
                },
            )
        return httpx.Response(404, json={"status_code": 404, "isSuccess": False, "error": {"code": "NOT_FOUND", "message": "x"}})

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(success_handler)) as mc:
        api = ChurnApiClient("http://testserver", client=mc)
        p_res = api.predict_single(valid_inputs, threshold=0.50)
        e_res = api.explain_single(valid_inputs, threshold=0.50, top_k=2)

    assert p_res.ok and p_res.data is not None
    assert p_res.data["threshold"] == 0.50
    assert e_res.ok and e_res.data is not None
    assert e_res.data["prediction"] == p_res.data

    pos_df, neg_df = parse_explanation_features(e_res.data["explanation"]["top_features"])
    assert len(pos_df) == 1 and pos_df.iloc[0]["Feature"] == "Contract"
    assert len(neg_df) == 1 and neg_df.iloc[0]["Feature"] == "OnlineBackup"

    # Test empty top_features, invalid response envelope, validation error, and unavailable API
    def empty_expl(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status_code": 200,
                "isSuccess": True,
                "data": {
                    "prediction": {"churn_probability": 0.1, "predicted_class": 0, "risk_category": "Low", "threshold": 0.31},
                    "explanation": {"method": "TreeSHAP", "output_space": "raw_log_odds", "calibrated_probability_explanation": False, "explanation_scope": "x", "base_log_odds": 0.0, "total_raw_log_odds": 0.0, "top_features": []},
                },
            },
        )

    def bad_expl(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status_code": 200, "isSuccess": True, "data": {"prediction": {}}})

    def val_err(_: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"status_code": 422, "isSuccess": False, "error": {"code": "VALIDATION_ERROR", "message": "Invalid input."}})

    def offline(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    for handler_fn, exp_ok, exp_code in [
        (empty_expl, True, None),
        (bad_expl, False, "INVALID_ENVELOPE"),
        (val_err, False, "VALIDATION_ERROR"),
        (offline, False, "API_UNAVAILABLE"),
    ]:
        with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler_fn)) as mc:
            api = ChurnApiClient("http://testserver", client=mc)
            r = api.explain_single(valid_inputs)
        assert r.ok is exp_ok
        assert r.error_code == exp_code


def test_session_state_persistence_and_invalidation(
    authoritative_schema: tuple[list[str], dict[str, list[str]]],
    valid_inputs: dict,
) -> None:
    """Verify session-state persistence and stale result invalidation on input/threshold changes."""
    features, _ = authoritative_schema
    state: dict = {}
    initialize_prediction_state(state, features, default_threshold=0.31)

    pred_data = {"churn_probability": 0.88, "predicted_class": 1, "risk_category": "High", "threshold": 0.31}
    store_prediction_result(state, valid_inputs, threshold=0.31, prediction_data=pred_data)
    store_explanation_result(
        state,
        {
            "prediction": pred_data,
            "explanation": {"top_features": [{"feature": "Contract", "contribution": 0.7, "direction": "increases_churn_score"}]},
        },
        top_k=8,
    )

    # Navigation without edits preserves prediction & explanation
    assert invalidate_stale_results(state, valid_inputs, 0.31) is False
    assert state[STATE_PREDICTION_RESULT] == pred_data
    assert state[STATE_EXPLANATION_RESULT] is not None

    # Changing threshold invalidates both prediction and explanation
    assert invalidate_stale_results(state, valid_inputs, 0.50) is True
    assert state[STATE_PREDICTION_RESULT] is None
    assert state[STATE_EXPLANATION_RESULT] is None

    # Re-store then change customer input -> invalidates stale explanation & prediction
    store_prediction_result(state, valid_inputs, threshold=0.50, prediction_data={**pred_data, "threshold": 0.50})
    store_explanation_result(state, {"prediction": {**pred_data, "threshold": 0.50}, "explanation": {"top_features": []}}, top_k=8)
    modified = {**valid_inputs, "tenure": 12}
    assert invalidate_stale_results(state, modified, 0.50) is True
    assert state[STATE_EXPLANATION_RESULT] is None
    assert state[STATE_SUBMITTED_PAYLOAD] is None
    assert state[STATE_SUBMITTED_THRESHOLD] is None

    # Reset clears everything cleanly
    reset_prediction_state(state, features, default_threshold=0.31)
    assert all(v is None for v in state[STATE_FORM_VALUES].values())
    assert state[STATE_PREDICTION_RESULT] is None


def test_shap_and_probability_charts_render_actual_values() -> None:
    """Verify Plotly gauge and SHAP horizontal bar chart encode exact values and raw-margin axis."""
    gauge = build_probability_gauge_chart(0.784, 0.31, "High")
    assert np.isclose(gauge.data[0].value, 78.4)
    assert np.isclose(gauge.data[0].gauge.threshold.value, 31.0)

    top_feats = [
        {"feature": "Contract", "contribution": 0.7134, "direction": "increases_churn_score"},
        {"feature": "tenure", "contribution": -0.412, "direction": "decreases_churn_score"},
    ]
    shap_fig = build_shap_contribution_chart(top_feats)
    assert list(shap_fig.data[0].y) == ["tenure", "Contract"]
    assert list(shap_fig.data[0].x) == [-0.412, 0.7134]
    assert "Raw XGBoost Log-Odds Margin" in shap_fig.layout.xaxis.title.text
    assert "%" not in shap_fig.layout.xaxis.title.text

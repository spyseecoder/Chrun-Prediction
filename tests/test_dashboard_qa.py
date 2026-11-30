"""End-to-end integration, session-state, API failure/recovery, and UI QA tests for the 6-page dashboard."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.api_client import ApiResult, ChurnApiClient
from dashboard.batch_utils import parse_uploaded_csv, validate_batch_dataframe
from dashboard.components.metric_cards import render_status_pill
from dashboard.state import store_uploaded_batch_dataset

_APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"

_VOCABULARIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

_EXPECTED_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def _model_info_ok() -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={
            "model_name": "xgboost",
            "model_type": "CalibratedClassifierCV",
            "calibration_method": "isotonic",
            "artifact_id": "89eb05361fa18c5f",
            "expected_feature_count": 19,
            "expected_features": list(_EXPECTED_FEATURES),
            "categorical_vocabularies": dict(_VOCABULARIES),
            "primary_threshold": 0.31,
            "supported_thresholds": [0.31, 0.50, 0.26],
        },
    )


def _health_ok() -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={"api_status": "ok", "model_loaded": True, "service_status": "healthy"},
    )


def test_status_pill_variants_include_info() -> None:
    """Verify info status pill renders dedicated info styling rather than warning fallback."""
    assert "status-info" in render_status_pill("Holdout n = 1,409", "info")
    assert "status-ok" in render_status_pill("Connected", "ok")
    assert "status-warn" in render_status_pill("Degraded", "warn")
    assert "status-err" in render_status_pill("Offline", "err")


def test_api_outage_at_startup_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify static pages stay usable offline, dynamic pages degrade safely, and recovery succeeds."""
    monkeypatch.setenv("HOME", "/tmp")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    api_state = {"online": False}

    def fake_health(self) -> ApiResult:  # type: ignore[no-untyped-def]
        if api_state["online"]:
            return _health_ok()
        return ApiResult(
            ok=False,
            status_code=None,
            data=None,
            error_code="API_UNAVAILABLE",
            error_message="Unable to connect to the prediction API service.",
        )

    def fake_info(self) -> ApiResult:  # type: ignore[no-untyped-def]
        if api_state["online"]:
            return _model_info_ok()
        return ApiResult(
            ok=False,
            status_code=None,
            data=None,
            error_code="API_UNAVAILABLE",
            error_message="Unable to connect to the prediction API service.",
        )

    monkeypatch.setattr(ChurnApiClient, "health_check", fake_health)
    monkeypatch.setattr(ChurnApiClient, "get_model_info", fake_info)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP_PATH), default_timeout=15).run()
    assert not at.exception
    # Overview shows offline warning while static KPIs remain intact
    assert len(at.warning) == 1
    assert "API_UNAVAILABLE" in at.warning[0].value

    # Static Model Performance and Retention Intelligence stay usable offline
    for static_page in ("Model Performance", "Retention Intelligence"):
        nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
        nav.set_value(static_page).run()
        assert not at.exception
        assert not at.error

    # Dynamic pages report offline cleanly without exceptions
    for dynamic_page in ("Customer Prediction", "Batch Prediction"):
        nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
        nav.set_value(dynamic_page).run()
        assert not at.exception
        assert len(at.error) == 1

    # Simulate API recovery + sidebar Refresh API Status
    api_state["online"] = True
    nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
    nav.set_value("Overview").run()
    refresh_btn = next(b for b in at.button if b.label == "Refresh API Status")
    refresh_btn.click().run()
    assert not at.exception
    assert not at.warning

    # Customer Prediction now renders full 19-feature form after recovery
    nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
    nav.set_value("Customer Prediction").run()
    assert not at.exception
    assert not at.error


def test_cross_page_state_reset_and_mid_session_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Reset Form clears widget values, mid-session outage handles failures, and batch state resets cleanly."""
    monkeypatch.setenv("HOME", "/tmp")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    fail_modes = {"predict_fail": False, "explain_timeout": False, "batch_fail": False}

    def fake_predict(self, record: dict[str, Any], threshold: float | None = None) -> ApiResult:  # type: ignore[no-untyped-def]
        if fail_modes["predict_fail"]:
            return ApiResult(ok=False, status_code=503, data=None, error_code="MODEL_UNAVAILABLE", error_message="Model unloaded")
        t = 0.31 if threshold is None else float(threshold)
        return ApiResult(
            ok=True,
            status_code=200,
            data={"churn_probability": 0.78, "predicted_class": 1, "risk_category": "High", "threshold": t},
        )

    def fake_explain(self, record: dict[str, Any], threshold: float | None = None, top_k: int | None = None) -> ApiResult:  # type: ignore[no-untyped-def]
        if fail_modes["explain_timeout"]:
            return ApiResult(ok=False, status_code=None, data=None, error_code="REQUEST_TIMEOUT", error_message="Timed out after 30.0s.")
        t = 0.31 if threshold is None else float(threshold)
        return ApiResult(
            ok=True,
            status_code=200,
            data={
                "prediction": {"churn_probability": 0.78, "predicted_class": 1, "risk_category": "High", "threshold": t},
                "explanation": {
                    "method": "TreeSHAP",
                    "output_space": "raw_log_odds",
                    "calibrated_probability_explanation": False,
                    "explanation_scope": "Underlying XGBoost raw-margin feature contributions.",
                    "base_log_odds": 0.045846,
                    "total_raw_log_odds": 1.25,
                    "top_features": [{"feature": "Contract", "contribution": 0.71, "direction": "increases_churn_score"}],
                },
            },
        )

    def fake_batch(self, records: list[dict[str, Any]], threshold: float | None = None) -> ApiResult:  # type: ignore[no-untyped-def]
        if fail_modes["batch_fail"]:
            return ApiResult(ok=False, status_code=422, data=None, error_code="VALIDATION_ERROR", error_message="Batch failed validation")
        t = 0.31 if threshold is None else float(threshold)
        return ApiResult(
            ok=True,
            status_code=200,
            data={
                "count": len(records),
                "threshold": t,
                "summary": {"predicted_churn_count": 1, "risk_category_counts": {"High": 1, "Moderate": 0, "Low": 0}},
                "predictions": [{"index": 0, "churn_probability": 0.78, "predicted_class": 1, "risk_category": "High", "threshold": t}],
            },
        )

    monkeypatch.setattr(ChurnApiClient, "health_check", lambda self: _health_ok())
    monkeypatch.setattr(ChurnApiClient, "get_model_info", lambda self: _model_info_ok())
    monkeypatch.setattr(ChurnApiClient, "predict_single", fake_predict)
    monkeypatch.setattr(ChurnApiClient, "explain_single", fake_explain)
    monkeypatch.setattr(ChurnApiClient, "predict_batch", fake_batch)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP_PATH), default_timeout=15).run()
    nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
    nav.set_value("Customer Prediction").run()

    sbs = {sb.label: sb for sb in at.selectbox}
    nis = {ni.label: ni for ni in at.number_input}
    sbs["gender"].set_value("Female")
    sbs["SeniorCitizen"].set_value("0 - No")
    sbs["Partner"].set_value("No")
    sbs["Dependents"].set_value("No")
    sbs["PhoneService"].set_value("Yes")
    sbs["MultipleLines"].set_value("No")
    sbs["InternetService"].set_value("Fiber optic")
    sbs["OnlineSecurity"].set_value("No")
    sbs["OnlineBackup"].set_value("No")
    sbs["DeviceProtection"].set_value("No")
    sbs["TechSupport"].set_value("No")
    sbs["StreamingTV"].set_value("Yes")
    sbs["StreamingMovies"].set_value("Yes")
    sbs["Contract"].set_value("Month-to-month")
    sbs["PaperlessBilling"].set_value("Yes")
    sbs["PaymentMethod"].set_value("Electronic check")
    nis["tenure (months)"].set_value(2)
    nis["MonthlyCharges"].set_value(95.5)
    nis["TotalCharges (blank allowed only if tenure = 0)"].set_value(191.0)
    next(b for b in at.button if b.label == "Submit Prediction").click().run()
    assert at.session_state["prediction_result"]["predicted_class"] == 1

    # Explainability timeout surfaces error cleanly without crashing or dropping form context
    fail_modes["explain_timeout"] = True
    next(r for r in at.radio if "Navigation" in (r.label or "")).set_value("Explainability").run()
    assert not at.exception
    assert any("REQUEST_TIMEOUT" in err.value for err in at.error)

    # Recovery on Explainability via Refresh Explanation
    fail_modes["explain_timeout"] = False
    next(b for b in at.button if b.label == "Refresh Explanation").click().run()
    assert not at.exception and not at.error
    assert at.session_state["explanation_result"] is not None

    # Return to Customer Prediction and verify Reset Form clears widget UI state & session_state
    next(r for r in at.radio if "Navigation" in (r.label or "")).set_value("Customer Prediction").run()
    next(b for b in at.button if b.label == "Reset Form").click().run()
    assert at.session_state["customer_form_values"]["gender"] is None
    assert at.session_state["prediction_result"] is None
    assert at.session_state["explanation_result"] is None
    sbs_after = {sb.label: sb for sb in at.selectbox}
    assert sbs_after["gender"].value is None

    # Navigate to Batch Prediction, inject CSV, test failed batch submission (no export button rendered)
    next(r for r in at.radio if "Navigation" in (r.label or "")).set_value("Batch Prediction").run()
    sample_row = {
        "customerID": "QA-001", "gender": "Female", "SeniorCitizen": "0", "Partner": "No",
        "Dependents": "No", "tenure": "2", "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": "95.5", "TotalCharges": "191.0",
    }
    raw_bytes = pd.DataFrame([sample_row]).to_csv(index=False).encode("utf-8")
    parsed = parse_uploaded_csv(raw_bytes, max_upload_bytes=5242880)
    val = validate_batch_dataframe(parsed.dataframe, _EXPECTED_FEATURES, _VOCABULARIES, 1000, 10000)
    store_uploaded_batch_dataset(
        at.session_state,
        dataset_signature=str(parsed.dataset_signature),
        filename="qa_batch.csv",
        file_size_bytes=len(raw_bytes),
        raw_df=parsed.dataframe,
        validation_result=val,
    )
    at.run()

    fail_modes["batch_fail"] = True
    next(b for b in at.button if b.label == "Run Batch Prediction").click().run()
    assert not at.exception
    assert any("VALIDATION_ERROR" in err.value for err in at.error)
    assert at.session_state["batch_submission_result"].ok is False

    # Reset Batch Workspace increments uploader key and clears dataset/submission cleanly
    prev_uploader_key = at.session_state["batch_uploader_key"]
    next(b for b in at.button if b.label == "Reset Batch Workspace").click().run()
    assert at.session_state["batch_raw_df"] is None
    assert at.session_state["batch_submission_result"] is None
    assert at.session_state["batch_uploader_key"] == prev_uploader_key + 1


def test_batch_reset_and_same_file_reupload_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full upload -> predict -> reset -> clear -> exact same-file re-upload -> predict cycle."""
    monkeypatch.setenv("HOME", "/tmp")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    class _FakeUploadedCsv:
        def __init__(self, name: str, raw: bytes) -> None:
            self.name = name
            self._raw = raw

        def getvalue(self) -> bytes:
            return self._raw

    sample_row = {
        "customerID": "REUPLOAD-001", "gender": "Female", "SeniorCitizen": "0", "Partner": "No",
        "Dependents": "No", "tenure": "2", "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": "95.5", "TotalCharges": "191.0",
    }
    raw_bytes = pd.DataFrame([sample_row]).to_csv(index=False).encode("utf-8")

    # Track simulated file uploader state keyed by Streamlit widget key
    uploader_slots: dict[str, Any] = {}
    observed_uploader_keys: list[str] = []

    def fake_file_uploader(label: str, type: Any = None, accept_multiple_files: bool = False, key: str | None = None, **kwargs: Any) -> Any:
        if key is not None:
            observed_uploader_keys.append(key)
            return uploader_slots.get(key)
        return None

    def fake_batch(self, records: list[dict[str, Any]], threshold: float | None = None) -> ApiResult:  # type: ignore[no-untyped-def]
        t = 0.31 if threshold is None else float(threshold)
        return ApiResult(
            ok=True,
            status_code=200,
            data={
                "count": len(records),
                "threshold": t,
                "summary": {"predicted_churn_count": 1, "risk_category_counts": {"High": 1, "Moderate": 0, "Low": 0}},
                "predictions": [{"index": 0, "churn_probability": 0.8079, "predicted_class": 1, "risk_category": "High", "threshold": t}],
            },
        )

    monkeypatch.setattr(st, "file_uploader", fake_file_uploader)
    monkeypatch.setattr(ChurnApiClient, "health_check", lambda self: _health_ok())
    monkeypatch.setattr(ChurnApiClient, "get_model_info", lambda self: _model_info_ok())
    monkeypatch.setattr(ChurnApiClient, "predict_batch", fake_batch)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP_PATH), default_timeout=15).run()
    next(r for r in at.radio if "Navigation" in (r.label or "")).set_value("Batch Prediction").run()
    assert observed_uploader_keys[-1] == "batch_csv_uploader_0"

    # 1. Upload valid CSV file into uploader key 0
    uploader_slots["batch_csv_uploader_0"] = _FakeUploadedCsv("customers.csv", raw_bytes)
    at.run()

    # 2. Confirm parsed and validated
    assert at.session_state["batch_filename"] == "customers.csv"
    assert at.session_state["batch_raw_df"] is not None
    assert at.session_state["batch_validation_result"].is_valid is True
    sig_first = at.session_state["batch_dataset_signature"]
    assert sig_first is not None

    # 3. Confirm predictions generated cleanly
    next(b for b in at.button if b.label == "Run Batch Prediction").click().run()
    sub1 = at.session_state["batch_submission_result"]
    assert sub1 is not None and sub1.ok is True and sub1.summary.total_submitted == 1
    assert any(ms.label == "Filter by Risk Category" for ms in at.multiselect)

    # 4. Click Reset Batch Workspace
    next(b for b in at.button if b.label == "Reset Batch Workspace").click().run()

    # 5 & 6. Previous file no longer in active uploader and data/predictions/filters are cleared
    assert at.session_state["batch_uploader_key"] == 1
    assert observed_uploader_keys[-1] == "batch_csv_uploader_1"
    assert at.session_state["batch_filename"] is None
    assert at.session_state["batch_raw_df"] is None
    assert at.session_state["batch_validation_result"] is None
    assert at.session_state["batch_dataset_signature"] is None
    assert at.session_state["batch_submission_result"] is None
    assert not any(ms.label == "Filter by Risk Category" for ms in at.multiselect)
    assert any("Upload a CSV file above" in info.value for info in at.info)

    # 7. Upload the exact same CSV bytes again into new uploader key 1
    uploader_slots["batch_csv_uploader_1"] = _FakeUploadedCsv("customers.csv", raw_bytes)
    at.run()

    # 8. Confirm SHA-256 skip check does NOT block re-upload and prediction succeeds again
    assert at.session_state["batch_filename"] == "customers.csv"
    assert at.session_state["batch_dataset_signature"] == sig_first
    assert at.session_state["batch_validation_result"].is_valid is True
    assert at.session_state["batch_submission_result"] is None  # Ready for fresh Run

    next(b for b in at.button if b.label == "Run Batch Prediction").click().run()
    sub2 = at.session_state["batch_submission_result"]
    assert sub2 is not None and sub2.ok is True and sub2.summary.total_submitted == 1

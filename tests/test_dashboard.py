"""Unit tests for dashboard configuration, API client, KPI extraction, and charts."""

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from dashboard.api_client import ChurnApiClient
from dashboard.components.charts import (
    build_churn_distribution_chart,
    build_confusion_matrix_chart,
    build_performance_summary_chart,
)
from dashboard.config import load_dashboard_config, load_overview_artifacts


def test_load_dashboard_config_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify dashboard config loads from YAML and honors env overrides."""
    monkeypatch.delenv("CHURN_API_BASE_URL", raising=False)
    monkeypatch.delenv("CHURN_API_TIMEOUT_SEC", raising=False)
    cfg = load_dashboard_config()
    assert cfg.title == "Customer Churn Prediction & Retention Intelligence"
    assert cfg.layout == "wide"
    assert cfg.api_base_url == "http://127.0.0.1:8000"
    assert cfg.primary_threshold == 0.31
    assert set(cfg.supported_thresholds) == {0.31, 0.50, 0.26}

    monkeypatch.setenv("CHURN_API_BASE_URL", "http://churn-api.internal:9000/")
    monkeypatch.setenv("CHURN_API_TIMEOUT_SEC", "22.5")
    cfg_env = load_dashboard_config()
    assert cfg_env.api_base_url == "http://churn-api.internal:9000"
    assert cfg_env.request_timeout_sec == 22.5


def test_load_overview_artifacts_matches_final_test_metrics(tmp_path: Path) -> None:
    """Verify Overview KPIs and holdout churn distribution match evaluation artifacts."""
    cfg = load_dashboard_config()
    artifacts = load_overview_artifacts(cfg.final_eval_summary_path, primary_threshold=cfg.primary_threshold)
    assert artifacts is not None

    assert artifacts.test_set_size == 1409
    assert artifacts.churned_count == 374
    assert artifacts.retained_count == 1035
    assert np.isclose(artifacts.churn_percentage, 26.54, atol=0.01)
    assert np.isclose(artifacts.retained_percentage, 73.46, atol=0.01)

    assert artifacts.roc_auc == 0.8481
    assert artifacts.pr_auc == 0.6613
    assert artifacts.f1_at_primary == 0.6463
    assert artifacts.recall_at_primary == 0.7914
    assert artifacts.balanced_accuracy_at_primary == 0.7769
    assert artifacts.brier_score == 0.1350
    assert artifacts.confusion_matrix_primary == {"tp": 296, "fp": 246, "tn": 789, "fn": 78}

    assert load_overview_artifacts(tmp_path / "missing.json") is None


def test_overview_plotly_charts_use_actual_artifact_values() -> None:
    """Verify Plotly charts render exact holdout counts and metrics."""
    cfg = load_dashboard_config()
    artifacts = load_overview_artifacts(cfg.final_eval_summary_path, primary_threshold=cfg.primary_threshold)
    assert artifacts is not None

    dist_fig = build_churn_distribution_chart(artifacts)
    assert list(dist_fig.data[0].values) == [1035, 374]

    perf_fig = build_performance_summary_chart(artifacts)
    assert np.isclose(max(perf_fig.data[0].x), 0.8481)

    cm_fig = build_confusion_matrix_chart(artifacts)
    assert [list(row) for row in cm_fig.data[0].z] == [[789, 246], [78, 296]]


def test_api_client_health_and_model_info_success() -> None:
    """Verify API client parses valid health and model_info envelopes."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/health":
            return httpx.Response(
                200,
                json={
                    "status_code": 200,
                    "isSuccess": True,
                    "data": {"api_status": "ok", "model_loaded": True, "service_status": "healthy"},
                },
            )
        if request.url.path == "/api/v1/model/info":
            return httpx.Response(
                200,
                json={
                    "status_code": 200,
                    "isSuccess": True,
                    "data": {
                        "model_name": "xgboost",
                        "model_type": "CalibratedClassifierCV",
                        "calibration_method": "isotonic",
                        "artifact_id": "89eb05361fa18c5f",
                        "expected_feature_count": 19,
                        "primary_threshold": 0.31,
                        "supported_thresholds": [0.31, 0.5, 0.26],
                    },
                },
            )
        return httpx.Response(404, json={"status_code": 404, "isSuccess": False, "error": {"code": "NOT_FOUND", "message": "Missing"}})

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler)) as mock_client:
        api = ChurnApiClient(base_url="http://testserver", client=mock_client)
        h = api.health_check()
        m = api.get_model_info()

    assert h.ok is True
    assert h.data == {"api_status": "ok", "model_loaded": True, "service_status": "healthy"}
    assert m.ok is True
    assert m.data is not None and m.data["expected_feature_count"] == 19


def test_api_client_connection_timeout_and_envelope_failures() -> None:
    """Verify connection errors, timeouts, non-JSON, malformed envelopes, and API errors."""
    def connect_fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    def timeout_fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    def bad_json(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    def bad_envelope(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    def api_error(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "status_code": 422,
                "isSuccess": False,
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Invalid customer input.",
                    "details": [{"field": "Contract", "reason": "Invalid choice"}],
                },
            },
        )

    for fn, expected_code in [
        (connect_fail, "API_UNAVAILABLE"),
        (timeout_fail, "REQUEST_TIMEOUT"),
        (bad_json, "INVALID_RESPONSE"),
        (bad_envelope, "INVALID_ENVELOPE"),
        (api_error, "VALIDATION_ERROR"),
    ]:
        with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(fn)) as mock_client:
            api = ChurnApiClient(base_url="http://testserver", client=mock_client)
            res = api.health_check()
        assert res.ok is False
        assert res.error_code == expected_code

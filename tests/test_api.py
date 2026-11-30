"""Integration and contract tests for the FastAPI churn prediction service."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest

from api.main import create_app
from churn_prediction.models.model_manager import ModelManager
from churn_prediction.utils.config import get_project_root


@pytest.fixture
def sample_customer() -> dict:
    """Return a valid high-risk customer payload."""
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


@pytest.fixture
def low_risk_customer() -> dict:
    """Return a valid low-risk customer payload."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 72,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 45.2,
        "TotalCharges": 3254.4,
    }


@pytest.fixture
def api_client() -> TestClient:
    """Create a TestClient backed by the real frozen model loaded on startup."""
    app = create_app()
    with TestClient(app) as client:
        yield client


def test_health_and_model_info_endpoints(api_client: TestClient) -> None:
    """Verify health, model info, and OpenAPI docs endpoints."""
    health = api_client.get("/api/v1/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json == {
        "status_code": 200,
        "isSuccess": True,
        "data": {
            "api_status": "ok",
            "model_loaded": True,
            "service_status": "healthy",
        },
    }

    info = api_client.get("/api/v1/model/info")
    assert info.status_code == 200
    i_json = info.json()
    assert i_json["status_code"] == 200
    assert i_json["isSuccess"] is True
    assert i_json["data"]["model_name"] == "xgboost"
    assert i_json["data"]["calibration_method"] == "isotonic"
    assert i_json["data"]["expected_feature_count"] == 19
    assert i_json["data"]["primary_threshold"] == 0.31
    assert set(i_json["data"]["supported_thresholds"]) == {0.31, 0.50, 0.26}

    assert api_client.get("/docs").status_code == 200
    assert api_client.get("/redoc").status_code == 200
    assert api_client.get("/openapi.json").status_code == 200


def test_single_prediction_and_thresholds(
    api_client: TestClient,
    sample_customer: dict,
) -> None:
    """Verify single prediction default and alternative thresholds."""
    resp = api_client.post("/api/v1/predict", json=sample_customer)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status_code"] == 200
    assert body["isSuccess"] is True
    data = body["data"]
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["predicted_class"] in (0, 1)
    assert data["risk_category"] in ("Low", "Moderate", "High")
    assert data["threshold"] == 0.31

    resp_50 = api_client.post("/api/v1/predict?threshold=0.50", json=sample_customer)
    assert resp_50.status_code == 200
    assert resp_50.json()["data"]["threshold"] == 0.50

    resp_26 = api_client.post("/api/v1/predict?threshold=0.26", json=sample_customer)
    assert resp_26.status_code == 200
    assert resp_26.json()["data"]["threshold"] == 0.26


def test_batch_prediction_preserves_order(
    api_client: TestClient,
    sample_customer: dict,
    low_risk_customer: dict,
) -> None:
    """Verify batch prediction returns ordered results and risk summary."""
    resp = api_client.post(
        "/api/v1/predict/batch",
        json={"records": [sample_customer, low_risk_customer]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status_code"] == 200
    assert body["isSuccess"] is True
    data = body["data"]
    assert data["count"] == 2
    assert data["threshold"] == 0.31
    assert [p["index"] for p in data["predictions"]] == [0, 1]
    assert data["predictions"][0]["churn_probability"] > data["predictions"][1]["churn_probability"]
    assert data["summary"]["predicted_churn_count"] == 1
    assert data["summary"]["risk_category_counts"]["High"] == 1
    assert data["summary"]["risk_category_counts"]["Low"] == 1


def test_validation_error_cases(
    api_client: TestClient,
    sample_customer: dict,
) -> None:
    """Verify invalid categories, missing fields, customerID, invalid threshold, and empty batch."""
    bad_cat = api_client.post("/api/v1/predict", json={**sample_customer, "Contract": "Ten year"})
    assert bad_cat.status_code == 422
    assert bad_cat.json()["isSuccess"] is False
    assert bad_cat.json()["error"]["code"] == "VALIDATION_ERROR"

    missing = dict(sample_customer)
    missing.pop("tenure")
    bad_missing = api_client.post("/api/v1/predict", json=missing)
    assert bad_missing.status_code == 422
    assert bad_missing.json()["isSuccess"] is False

    extra_id = api_client.post("/api/v1/predict", json={**sample_customer, "customerID": "9999-TEST"})
    assert extra_id.status_code == 422

    bad_thresh = api_client.post("/api/v1/predict?threshold=0.42", json=sample_customer)
    assert bad_thresh.status_code == 422
    assert bad_thresh.json()["error"]["code"] == "VALIDATION_ERROR"

    empty_batch = api_client.post("/api/v1/predict/batch", json={"records": []})
    assert empty_batch.status_code == 422


def test_oversized_batch_rejected(
    api_client: TestClient,
    sample_customer: dict,
) -> None:
    """Verify oversized batch (> max_batch_size) returns 413 PAYLOAD_TOO_LARGE."""
    oversized = {"records": [sample_customer] * 1001}
    resp = api_client.post("/api/v1/predict/batch", json=oversized)
    assert resp.status_code == 413
    body = resp.json()
    assert body["isSuccess"] is False
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_model_load_failure_returns_503_without_leaking_paths(
    tmp_path: Path,
    sample_customer: dict,
) -> None:
    """Verify startup load failure degrades health and prediction endpoints cleanly."""
    real_root = get_project_root()
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy(real_root / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    shutil.copy(real_root / "config" / "model_config.yaml", tmp_path / "config" / "model_config.yaml")

    broken_manager = ModelManager(project_root=tmp_path)
    app = create_app(project_root=real_root, model_manager=broken_manager)

    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 503
        assert h.json()["isSuccess"] is False
        assert h.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        assert str(tmp_path) not in h.text

        p = client.post("/api/v1/predict", json=sample_customer)
        assert p.status_code == 503
        assert p.json()["error"]["code"] == "MODEL_UNAVAILABLE"

        e = client.post("/api/v1/explain", json=sample_customer)
        assert e.status_code == 503
        assert e.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_explain_endpoint_valid_parity_and_mapping(
    api_client: TestClient,
    sample_customer: dict,
    low_risk_customer: dict,
) -> None:
    """Verify /api/v1/explain matches /api/v1/predict and returns valid raw-margin SHAP."""
    for cust in (sample_customer, low_risk_customer):
        for thresh in (0.31, 0.50, 0.26):
            pred_resp = api_client.post(f"/api/v1/predict?threshold={thresh}", json=cust)
            exp_resp = api_client.post(f"/api/v1/explain?threshold={thresh}&top_k=19", json=cust)
            assert pred_resp.status_code == 200
            assert exp_resp.status_code == 200

            body = exp_resp.json()
            assert body["status_code"] == 200
            assert body["isSuccess"] is True
            assert body["data"]["prediction"] == pred_resp.json()["data"]
            assert "customerID" not in exp_resp.text

            expl = body["data"]["explanation"]
            assert expl["method"] == "TreeSHAP"
            assert expl["output_space"] == "raw_log_odds"
            assert expl["calibrated_probability_explanation"] is False
            assert expl["explanation_scope"] == (
                "Underlying XGBoost raw-margin feature contributions; "
                "not direct explanations of isotonic-calibrated probabilities."
            )
            feats = expl["top_features"]
            assert len(feats) == 19
            abs_vals = [abs(f["contribution"]) for f in feats]
            assert abs_vals == sorted(abs_vals, reverse=True)
            for f in feats:
                assert np.isfinite(f["contribution"])
                expected_dir = (
                    "increases_churn_score"
                    if f["contribution"] > 0
                    else "decreases_churn_score"
                    if f["contribution"] < 0
                    else "neutral"
                )
                assert f["direction"] == expected_dir


def test_explain_endpoint_default_top_k_validation_and_concurrency(
    api_client: TestClient,
    sample_customer: dict,
) -> None:
    """Verify default top_k=8, validation errors, and concurrent request consistency."""
    default_resp = api_client.post("/api/v1/explain", json=sample_customer)
    assert default_resp.status_code == 200
    assert len(default_resp.json()["data"]["explanation"]["top_features"]) == 8

    # Error handling cases
    assert api_client.post("/api/v1/explain", json={**sample_customer, "Contract": "Bad"}).status_code == 422
    missing = dict(sample_customer)
    missing.pop("tenure")
    assert api_client.post("/api/v1/explain", json=missing).status_code == 422
    assert api_client.post("/api/v1/explain", json={**sample_customer, "customerID": "X-1"}).status_code == 422
    assert api_client.post("/api/v1/explain?threshold=0.45", json=sample_customer).status_code == 422
    assert api_client.post("/api/v1/explain?top_k=0", json=sample_customer).status_code == 422
    assert api_client.post("/api/v1/explain?top_k=25", json=sample_customer).status_code == 422

    # Concurrency check
    def _call(_: int) -> dict:
        return api_client.post("/api/v1/explain", json=sample_customer).json()["data"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, range(8)))
    assert all(r == results[0] for r in results)

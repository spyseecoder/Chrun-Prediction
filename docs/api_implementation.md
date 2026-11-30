# FastAPI Model Serving — Implementation Guide

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Execution ID:** 011<br>
**Model Artifact:** `models/selected_model.joblib` (`CalibratedClassifierCV`, `isotonic`, 5-fold `XGBClassifier` ensemble)<br>

---

## 1. Implemented Architecture & Project Structure

The serving layer cleanly separates HTTP transport/validation (`api/`) from framework-independent ML lifecycle and scoring logic (`src/churn_prediction/models/`):

```text
src/churn_prediction/
├── models/
│   ├── model_manager.py     # Singleton startup artifact loader, SHA-256 check, public metadata
│   └── inference.py         # Framework-independent validation, DataFrame alignment, vectorized scoring
└── utils/
    └── logging.py           # Rotating JSON logger writing to logs/application/api.log

api/
├── __init__.py
├── main.py                  # FastAPI app factory, lifespan startup/shutdown, middleware, error handlers
├── dependencies.py          # Shared request dependency providers
├── schemas/
│   ├── __init__.py
│   ├── request.py           # Pydantic v2 input schemas enforcing 19 exact model features
│   └── response.py          # Unified success/error response envelopes
└── routes/
    ├── __init__.py
    ├── health.py            # GET /api/v1/health
    ├── model.py             # GET /api/v1/model/info
    ├── prediction.py        # POST /api/v1/predict, POST /api/v1/predict/batch
    └── explain.py           # POST /api/v1/explain

tests/
├── test_inference.py        # Unit & parity tests for ModelManager and ChurnInferenceService
└── test_api.py              # FastAPI endpoint, validation, error envelope, and failure tests
```

---

## 2. Dependencies Added

Added only the two approved serving dependencies inside the existing Python `3.12.3` virtual environment (`requirements.txt` and `pyproject.toml`):
- `fastapi==0.165.0` (includes `pydantic==2.14.4`, `starlette==1.10.0`)
- `uvicorn[standard]==0.55.0`

*(Existing packages such as `httpx==0.29.0`, `python-json-logger==4.2.0`, `joblib==1.6.0`, `pandas==3.1.1`, `xgboost==3.4.1`, and `scikit-learn==1.9.1` were reused without upgrading unrelated packages.)*

---

## 3. Model Loading Lifecycle & Inference Workflow

1. **Startup (`lifespan` in `api/main.py`):** Instantiates `ModelManager` once and calls `load()`, verifying `models/selected_model.joblib` exists, deserializing it via `joblib`, verifying `predict_proba` and `feature_names_in_` match the 19 configured predictors (excluding `customerID` and `Churn`), extracting `OneHotEncoder.categories_`, and computing the SHA-256 checksum (`89eb05361fa18c5fa19663b26c5dca937719e9a6de4b32a9cfc407f99417860f`). If loading fails, the error is logged internally and readiness/prediction endpoints return `503 MODEL_UNAVAILABLE` cleanly without leaking paths.
2. **Framework-Independent Inference (`ChurnInferenceService`):**
   - Validates thresholds strictly against `config/model_config.yaml` (`serving.allowed_thresholds`: `[0.31, 0.50, 0.26]`, default `0.31`).
   - Validates every input record against the 19 model features and extracted categorical vocabularies, building an ordered `pandas.DataFrame` matching `feature_names_in_`.
   - Calls `model.predict_proba(df)[:, 1]` once (vectorized for batches) and classifies `predicted_class = int(prob >= threshold)` and `risk_category` (`High` for `p >= 0.60`, `Moderate` for `0.31 <= p < 0.60`, `Low` for `p < 0.31`).

---

## 4. API Endpoints & Examples

OpenAPI documentation is served at `/docs` (Swagger UI), `/redoc` (ReDoc), and `/openapi.json`.

### `GET /api/v1/health`
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "api_status": "ok",
    "model_loaded": true,
    "service_status": "healthy"
  }
}
```

### `GET /api/v1/model/info`
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "model_name": "xgboost",
    "model_type": "CalibratedClassifierCV",
    "calibration_method": "isotonic",
    "artifact_id": "89eb05361fa18c5f",
    "expected_feature_count": 19,
    "primary_threshold": 0.31,
    "supported_thresholds": [0.31, 0.5, 0.26]
  }
}
```

### `POST /api/v1/predict` (Optional query param `?threshold=0.31|0.50|0.26`)
**Request:**
```json
{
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
  "TotalCharges": 95.1
}
```
**Response (`200 OK`):**
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "churn_probability": 1.0,
    "predicted_class": 1,
    "risk_category": "High",
    "threshold": 0.31
  }
}
```

### `POST /api/v1/predict/batch` (Optional query param `?threshold=0.31|0.50|0.26`)
- Accepts `{"records": [ ... ]}` (`1 <= len(records) <= 1000`, configurable via `serving.max_batch_size` in `config/model_config.yaml`; `max_request_body_bytes = 1048576` = `1 MiB` to bound per-request memory and latency).
- **Partially Invalid Batch Strategy (Atomic Validation):** All records are validated together before scoring; if any record fails validation, the entire request fails with `422 VALIDATION_ERROR` identifying the failing record index and field so no records are silently dropped and ordering guarantees remain exact.

### `POST /api/v1/explain` (Optional query params `?threshold=0.31|0.50|0.26&top_k=1..19`)
- Accepts the same 19-feature `CustomerFeaturesRequest` payload as `/api/v1/predict`.
- **SHAP Methodology & Calibration Distinction:** Reuses `compute_ensemble_tree_shap` across the 5 fold-level `XGBClassifier` pipelines using pre-initialized `shap.TreeExplainer` instances (`build_ensemble_tree_explainers`, warmed up once at startup without full-dataset computation) and aggregates the `45` encoded SHAP values into the `19` original features by summing dummy-level log-odds contributions.
- **Scope:** Outputs explicitly set `output_space="raw_log_odds"`, `calibrated_probability_explanation=false`, and `explanation_scope="Underlying XGBoost raw-margin feature contributions; not direct explanations of isotonic-calibrated probabilities."` Positive contributions are labeled `increases_churn_score`, negative as `decreases_churn_score`, and zero as `neutral`.
- **Performance Characteristics & Limitations:**
  - Reusing startup-initialized `TreeExplainer`s reduces single-customer SHAP compute from `~442 ms` (fresh construction) to `~44 ms` in-process (`~99.5 ms` mean end-to-end HTTP latency across 5 calls; `~10.4 MB` memory for the 5 explainer objects).
  - Limited to single-customer explanations (`POST /api/v1/explain`); batch SHAP is intentionally excluded to avoid high per-request CPU load.
  - Because `IsotonicRegression` is piecewise-constant, small changes in raw log-odds near flat plateaus may not shift the calibrated probability linearly.

---

## 5. Validation, Error Handling & Application Logging

- **Validation Rules:** Strict `extra="forbid"` rejects unknown fields (including `customerID` and `Churn`), rejects booleans on numeric fields, enforces `SeniorCitizen` in `{0, 1}`, `tenure >= 0`, `MonthlyCharges > 0`, exact 15 categorical vocabularies, and `TotalCharges` blank/`None` normalization to `0.0` **only** when `tenure == 0`.
- **Error Envelope:** All errors (`400`, `413`, `422`, `500`, `503`) return `{"status_code": ..., "isSuccess": false, "error": {"code": ..., "message": ..., "details": ...}}` with no stack traces or filesystem paths.
- **Application Logging:** Structured JSON logs are written to `logs/application/api.log` via `RotatingFileHandler` (startup, model load & SHA-256, request latency/status, prediction summary counts, validation failures, errors, shutdown) without logging raw customer records.

---

## 6. How to Run and Test Locally

Start the FastAPI server locally inside the project virtual environment:

```bash
source venv/bin/activate && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Run the complete test suite:

```bash
source venv/bin/activate && python -m pytest
```

**Verified Test Results:** `38 passed` (`tests/test_api.py`, `tests/test_inference.py`, and all existing preprocessing, baseline, tuning, threshold/calibration, final evaluation, and explainability suites), plus live HTTP smoke verification against `uvicorn`.

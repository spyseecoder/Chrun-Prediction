# Model Serving Architecture Assessment

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Execution ID:** 010<br>
**Status:** Assessment & Design Proposal (API Not Yet Implemented)<br>
**Evaluated Artifact:** `models/selected_model.joblib` (`CalibratedClassifierCV`, `isotonic`, 5-fold `XGBClassifier` ensemble)<br>

---

## 1. Inspection of Existing Architecture & Model Interface

### Current Repository & Dependencies
- **Existing Skeleton:** `api/` and `api/routes/` exist as placeholder directories (`.gitkeep` only), `dashboard/` exists for a future UI phase, `logs/application/` is git-ignored for runtime logs, and `src/churn_prediction/` holds modular data, modeling, explainability, and configuration utilities.
- **Current `requirements.txt` (`11` core packages):** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `xgboost`, `imbalanced-learn`, `shap`, `jupyter`, `pytest`, `pyyaml`.
- **Serving-Adjacent Packages Already Installed in `venv`:** `httpx==0.29.0` (HTTP client & ASGI test client), `anyio==4.16.0`, `jsonschema==4.26.0`, `python-json-logger==4.2.0`, `joblib==1.6.0`, `tornado==6.6.1`, `requests==2.34.2`. No web API framework (`fastapi`, `flask`, `streamlit`, `uvicorn`) is currently installed.

### Frozen Model Artifact Interface
Inspection of `models/selected_model.joblib` (`4.2 MB`, SHA-256 `89eb05361fa18c5fa19663b26c5dca937719e9a6de4b32a9cfc407f99417860f`) and `models/selected_model_config.json` confirms:
- **Wrapper Class:** `sklearn.calibration.CalibratedClassifierCV` (`method='isotonic'`, `cv=StratifiedKFold(5, shuffle=True, random_state=42)`), containing 5 fitted fold wrappers (`Pipeline(preprocessor -> XGBClassifier)` + `IsotonicRegression`).
- **Expected Input (`feature_names_in_`):** A `pandas.DataFrame` containing **19 untransformed columns**:
  - **4 Numerical:** `SeniorCitizen` (`0` or `1`), `tenure` (`int >= 0`), `MonthlyCharges` (`float > 0`), `TotalCharges` (`float >= 0`).
  - **15 Categorical:** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
- **Excluded Column:** `customerID` is not part of `feature_names_in_` and must never enter model inputs.
- **Prediction Interface & Thresholds:** `model.predict_proba(df)[:, 1]` returns calibrated churn probabilities in `[0.0, 1.0]`. Pre-validated thresholds are **`0.31`** (primary F1-optimal), **`0.50`** (default reference), and **`0.26`** (secondary balanced-accuracy optimal).

---

## 2. Serving Architecture Options & Trade-Off Comparison

| Criterion | **FastAPI + Uvicorn (Recommended)** | **Flask + Gunicorn** | **Streamlit Direct Inference** | **Tornado / Stdlib + `jsonschema`** |
|---|---|---|---|---|
| **Development Complexity** | Low–Moderate; clean declarative routing and typed schemas | Low; minimal boilerplate, but validation/docs require extra wiring | Very Low for UI demos, High for programmatic API consumers | Moderate–High; manual routing, serialization, and lifecycle handling |
| **Dependency Overhead** | Adds `fastapi`, `uvicorn[standard]` (Pydantic included; `httpx` already in `venv`) | Adds `flask`, `gunicorn`, plus validation library (`marshmallow`/`pydantic`) | Adds `streamlit` (+ heavy frontend bundle), no REST API | Zero new dependencies (`tornado`, `jsonschema` already in `venv`) |
| **Input Validation** | Strong automatic schema, enum, range, and type validation via Pydantic | Manual or third-party extension (`marshmallow`/`pydantic`) | UI widget constraints only; no programmatic API contract | Manual validation calls via `jsonschema` |
| **API Documentation** | Automatic OpenAPI 3.1, Swagger UI (`/docs`), ReDoc (`/redoc`) | Requires `flasgger` / `flask-smorest` / `apispec` | None (not an API server) | Manual specification maintenance |
| **Batch Prediction Support** | Clean JSON batch payload -> single vectorized `DataFrame` call | Clean JSON batch payload -> single vectorized `DataFrame` call | Poor fit for programmatic batch REST callers | Possible, but manual error/payload handling |
| **Maintainability** | High; strict separation of `api/` HTTP layer and `src/` inference logic | High if structured carefully; weaker built-in typing contract | Low for multi-consumer serving; couples UI state with model memory | Lower; bespoke web plumbing increases maintenance burden |
| **Testing** | Native `TestClient` backed by `httpx` (already installed) + `pytest` | Built-in `app.test_client()` + `pytest` | Difficult to unit-test REST contracts cleanly | Custom Tornado `AsyncHTTPTestCase` boilerplate |
| **Future Dashboard Integration** | Ideal; `dashboard/` (Streamlit) consumes `api/` over HTTP cleanly | Good; `dashboard/` consumes Flask endpoints over HTTP | Monolithic; forces dashboard to own model loading/concurrency | Works, but lacks typed client/OpenAPI ergonomics |

### Recommendation: FastAPI + Uvicorn (with Framework-Agnostic Inference Service)
**Recommended Choice:** **FastAPI** served via **Uvicorn**, delegating all ML logic to a framework-agnostic inference service module under `src/churn_prediction/models/inference.py`.

**Justification & Trade-Offs:**
1. **Contract-First Reliability:** The selected model requires strict alignment across 19 heterogeneous features (numerical constraints, 15 categorical vocabularies, and `TotalCharges`/`tenure` consistency). Pydantic validation enforces this contract automatically before data reaches `pandas`/`scikit-learn`.
2. **Testability with Existing Tooling:** `pytest` and `httpx` (FastAPI's `TestClient` backend) are already installed in `venv`.
3. **Decoupled Dashboard Support:** Keeping `models/selected_model.joblib` (`4.2 MB`, 5-fold ensemble) loaded once inside the API process allows a future `dashboard/` UI (Streamlit) and external CRM/retention tools to share identical threshold, calibration, and SHAP explanation logic over HTTP without duplicating model state.
4. **Trade-Off Accepted:** Requires adding 2 runtime packages (`fastapi` and `uvicorn[standard]`) in the API implementation phase, which is explicitly planned in the repository roadmap (`README.md`) and justified over reinventing HTTP routing/validation in Tornado or coupling inference into Streamlit.

---

## 3. Proposed Project Structure

```text
customer-churn-prediction/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory, lifespan model loader, error handlers, logging
│   ├── dependencies.py      # Shared dependency providers (loaded model service, config)
│   ├── schemas.py           # Pydantic request/response models & standard envelope
│   └── routes/
│       ├── __init__.py
│       ├── health.py        # GET /api/v1/health, GET /api/v1/model/info
│       ├── predict.py       # POST /api/v1/predict, POST /api/v1/predict/batch
│       └── explain.py       # POST /api/v1/explain
├── src/churn_prediction/
│   └── models/
│       └── inference.py     # Framework-agnostic ChurnPredictor (load, SHA check, predict, explain)
└── tests/
    ├── test_inference.py    # Unit tests for ChurnPredictor without HTTP
    └── test_api.py          # FastAPI endpoint contract, validation, and error envelope tests
```

---

## 4. Prediction Behavior & Threshold Rules

1. **Frozen Model Loading:** On application startup (`lifespan`), `ChurnPredictor` reads paths and settings from `config/config.yaml` and `config/model_config.yaml`, verifies `models/selected_model.joblib` SHA-256 matches `models/selected_model_config.json` / expected digest, and loads the `CalibratedClassifierCV` object once into memory. No retraining, recalibration, or threshold tuning occurs.
2. **Input Validation & Cleaning Parity:**
   - Accepts the exact 19 untransformed model features (`gender` through `TotalCharges`).
   - Validates `tenure >= 0`, `MonthlyCharges > 0`, `TotalCharges >= 0`, `SeniorCitizen` in `{0, 1}`, and exact observed categorical values.
   - If `TotalCharges` is omitted/null or blank string **only** when `tenure == 0`, sets `TotalCharges = 0.0` (matching training cleaning rules in `src/churn_prediction/data/preprocessing.py`); missing `TotalCharges` when `tenure > 0` returns a `422` validation error.
   - Unknown/unseen categorical strings can either be rejected at the API boundary via strict `Literal` enums (recommended for API data hygiene) or explicitly documented; strict enum validation is recommended in `api/schemas.py` to catch upstream typos immediately.
3. **Probability, Thresholding, and Risk Tiers:**
   - Calls `model.predict_proba(input_df)[:, 1]` once (vectorized across all rows for batch requests).
   - Default decision threshold: **`0.31`** (primary OOF F1-optimal).
   - Optional `threshold` parameter strictly restricted to documented values `{0.31, 0.50, 0.26}`.
   - Predicted label: `1` (`"Yes"`) if `probability >= threshold` else `0` (`"No"`).
   - Risk tier classification (independent of threshold override, matching Phase 8):
     - `low_risk`: `probability < 0.31`
     - `moderate_risk`: `0.31 <= probability < 0.60`
     - `high_risk`: `probability >= 0.60`
4. **Explainability Endpoint Behavior (`/api/v1/explain`):**
   - Computes single-record 5-fold TreeSHAP via `churn_prediction.explainability.shap_analysis.compute_ensemble_tree_shap` and aggregates `45` encoded features into `19` original features.
   - Explicitly includes an `explanation_scope` notice clarifying that SHAP values explain the raw 5-fold XGBoost log-odds margin rather than calibrated probability deltas.

---

## 5. Logging, Security, Validation & Testing Strategy

### Application Logging
- Write structured JSON logs to `logs/application/api.log` using `python-json-logger` (already installed in `venv`) with rotating file handling (`RotatingFileHandler`), separated cleanly from `logs/execution/`.
- Log request ID, endpoint, HTTP status, latency (ms), threshold used, batch size, and predicted risk-tier counts. Never log raw customer payloads or sensitive fields at `INFO` level.

### Security & Operational Guardrails
- **Error Handling:** Global exception handlers map validation, payload-size, and unexpected errors into the unified error envelope; stack traces and internal paths are logged internally only and never exposed in HTTP responses.
- **Model Artifact Integrity:** Verify `models/selected_model.joblib` SHA-256 at startup; fail readiness (`/health` returns `503` / `isSuccess: false`) if missing or corrupted.
- **API Documentation Exposure:** Control `/docs`, `/redoc`, and `/openapi.json` via `APP_ENV` (`.env`): enabled in `development`, disabled by default when `APP_ENV=production`.
- **Request & Batch Limits:** Enforce max HTTP body size (e.g., `1 MB` via middleware, returning `413`), max batch prediction size (`1,000` records per `POST /api/v1/predict/batch` call), and single-record scope for `POST /api/v1/explain` (because 5-fold TreeSHAP is computationally heavier than `predict_proba`).
- **Authentication:** Deferred at this stage; not introduced unless explicitly justified and approved for deployment.

### Testing Strategy
1. **Unit Tests (`tests/test_inference.py`):** Test `ChurnPredictor` loading, SHA-256 verification, schema validation, `TotalCharges`/`tenure == 0` parity, threshold switching (`0.31`, `0.50`, `0.26`), batch vectorization, and SHAP output alignment.
2. **API Integration Tests (`tests/test_api.py`):** Use FastAPI `TestClient` (`httpx`) to verify every endpoint (`200`, `400`/`422`, `413`, `503`), exact response envelope (`status_code`, `isSuccess`, `data` / `error`), OpenAPI schema generation, and zero leakage of stack traces or `customerID`.

---

## 6. Dependencies Required & Implementation Sequence

### Minimal New Dependencies (Phase 10)
- `fastapi` (includes `pydantic` and `starlette`)
- `uvicorn[standard]`
*(Already present in `venv`: `httpx`, `anyio`, `python-json-logger`, `pyyaml`, `joblib`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `pytest`.)*

### Proposed Implementation Sequence
1. **Step 1:** Add `serving:` configuration block to `config/config.yaml` / `config/model_config.yaml` (model path, expected SHA-256, allowed thresholds, risk tiers, batch/body limits).
2. **Step 2:** Implement `src/churn_prediction/models/inference.py` + `tests/test_inference.py` (verified against `models/selected_model.joblib` and `test_predictions.csv` parity).
3. **Step 3:** Add `fastapi` and `uvicorn[standard]` to `requirements.txt` and install in `venv`.
4. **Step 4:** Implement `api/schemas.py`, `api/dependencies.py`, `api/routes/` (`health.py`, `predict.py`, `explain.py`), and `api/main.py` with structured logging to `logs/application/`.
5. **Step 5:** Implement `tests/test_api.py` and run full `pytest` suite + smoke startup verification.

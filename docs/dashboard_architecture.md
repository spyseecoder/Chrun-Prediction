# Dashboard Architecture Assessment

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Execution ID:** 013<br>
**Status:** Architecture Assessment & Design Proposal (No Dashboard Implementation Yet)<br>
**Backend Dependency:** FastAPI Model Serving API (`api/main.py`, endpoints `/api/v1/*`)<br>

---

## 1. Inspection of Existing Project & Serving Contracts

- **Current `dashboard/` State:** Contains `.gitkeep` only; no UI framework (`streamlit`, `dash`, `plotly`, `altair`) is installed in `venv` yet (`node` and `npm` exist on the host, while `httpx==0.29.0` and `requests==2.34.2` are already installed in `venv`).
- **Pre-Computed Evaluation & Explainability Artifacts Available (Read-Only):**
  - `reports/evaluation/final_test_results/` (`final_evaluation_summary.json`, `test_metrics_by_threshold.csv`, `test_confusion_matrices.csv`, `test_calibration_comparison.csv`, `generalization_comparison.csv`, `test_confidence_intervals.csv`, `test_predictions.csv`)
  - `reports/evaluation/explainability/` (`shap_global_importance_aggregated.csv`, `shap_global_importance_encoded.csv`, `customer_cohort_summary.csv`, `retention_segment_analysis.csv`, `representative_customer_explanations.csv`, `explainability_summary.json`)
  - `reports/figures/` (`01` through `24` generated PNG charts)
- **Live FastAPI Endpoints (`api/`):**
  - `GET /api/v1/health` → `{status_code, isSuccess, data: {api_status, model_loaded, service_status}}`
  - `GET /api/v1/model/info` → `{status_code, isSuccess, data: {model_name, model_type, calibration_method, artifact_id, expected_feature_count, primary_threshold, supported_thresholds}}`
  - `POST /api/v1/predict` → `{status_code, isSuccess, data: {churn_probability, predicted_class, risk_category, threshold}}`
  - `POST /api/v1/predict/batch` → `{status_code, isSuccess, data: {count, threshold, summary: {predicted_churn_count, risk_category_counts}, predictions: [{index, churn_probability, predicted_class, risk_category, threshold}]}}`
  - `POST /api/v1/explain` → `{status_code, isSuccess, data: {prediction: {...}, explanation: {method, output_space, calibrated_probability_explanation, explanation_scope, base_log_odds, total_raw_log_odds, top_features: [{feature, contribution, direction}]}}}`

> **Core Architectural Constraint:** The dashboard must act purely as an HTTP client to the FastAPI service and read-only viewer of `reports/evaluation/` artifacts. It must **never** import `joblib`, `ModelManager`, or load `models/selected_model.joblib` directly.

---

## 2. Dashboard Framework Evaluation

| Criterion | **Streamlit (Recommended)** | **React + Vite (TypeScript SPA)** | **Dash (Plotly)** | **Gradio / Shiny for Python** |
|---|---|---|---|---|
| **Development Complexity** | Low; declarative Python components with multipage routing | High; separate JS/TS build toolchain, state management, and form schemas | Moderate; verbose callback wiring for multipage state and forms | Low for single-form demos; awkward for 6-section analytical portals |
| **Python Integration** | Native; directly shares `config/*.yaml` and `src/churn_prediction/utils/config.py` | None; requires duplicating schemas/constants in TypeScript | Native Python; runs inside `venv` | Native Python |
| **API Integration** | Clean `httpx` client calling FastAPI `/api/v1/*` with typed handling | Standard `fetch`/`axios`, requires CORS config on FastAPI | `httpx`/`requests` inside Dash callbacks | `httpx`/`requests` inside handlers |
| **Interactive Visualizations** | Native Altair/Vega-Lite + seamless `plotly` support (`st.plotly_chart`) | High (`recharts`, `plotly.js`, `d3`), high integration effort | Native `plotly` (`dcc.Graph`) with full callback cross-filtering | Basic `matplotlib`/`plotly` wrappers |
| **Customer Prediction Form** | Native typed form widgets (`st.selectbox`, `st.number_input`, `st.form`) | Full custom UI control, requires manual form/validation libraries | Supported via `dash-core-components` / `dash-bootstrap-components` | Simple input widgets; less structured for 19-field validation |
| **Batch CSV Upload** | Built-in `st.file_uploader`, `pandas` schema check, `st.dataframe`, `st.download_button` | Requires client CSV parser (`papaparse`) + custom table/export | `dcc.Upload` (base64 decoding) + `dash_table` boilerplate | Basic file upload; limited table UX |
| **Explainability Plots** | Clear interactive Plotly horizontal signed SHAP bars + hover tooltips | Custom SVG/chart library | Native Plotly horizontal bars | Basic static/plot components |
| **Customization** | Moderate (clean corporate layout via multipage + CSS theming) | Complete pixel-level control | High (HTML/CSS/Bootstrap components) | Low–Moderate |
| **Deployment Complexity** | Low; single Python ASGI/Tornado process talking to FastAPI | Medium–High; requires Node build + static asset hosting + CORS | Low–Medium; Flask/Gunicorn process talking to FastAPI | Low |
| **Dependency Overhead** | Adds `streamlit` (+ optional `plotly` for interactive charts) | Adds Node/npm `node_modules` ecosystem alongside Python `venv` | Adds `dash` + `plotly` + `flask` + `werkzeug` (redundant web stack) | Adds `gradio` or `shiny` + heavy asset deps |
| **Maintainability** | High for Python ML/Data teams; zero cross-language schema drift | Splits team across Python backend and TypeScript frontend | Moderate; callback spaghetti risk as pages grow | Lower for multi-page enterprise analytics |

### Technical Recommendation: Streamlit (+ Plotly)
**Recommended Framework:** **Streamlit** (with **Plotly** for interactive ROC/PR, calibration, confusion matrix, SHAP contribution, and retention segment charts), structured as a modular multipage Python package under `dashboard/` consuming FastAPI via `httpx`.

**Technical Rationale (Beyond Ease of Implementation):**
1. **Single-Source-of-Truth Config & Schema Alignment:** Running in the same Python 3.12.3 environment allows `dashboard/` to read `config/config.yaml` and `config/model_config.yaml` directly—sharing exact threshold options (`0.31`, `0.50`, `0.26`), risk boundaries (`0.60`, `0.31`), `max_batch_size` (`1000`), and the 19-column schema without duplicating constants into TypeScript or running a second Flask server (as Dash would).
2. **DataFrame-Native Batch CSV Workflow:** Section D requires strict pre-flight CSV validation without silently modifying customer inputs, tabular inspection, and downloadable predictions—tasks where `pandas` + Streamlit's upload/table/download primitives minimize serialization bugs.
3. **Clean Separation & Future-Proofing:** Because all inference runs through FastAPI (`/api/v1/*`) and all dashboard HTTP logic is isolated in `dashboard/api_client.py`, the FastAPI backend remains completely frontend-agnostic if a React + Vite portal is ever introduced later for high-concurrency external traffic.
4. **Trade-Offs Accepted:** Streamlit offers less bespoke CSS control than React and re-runs Python scripts on interaction (mitigated by keeping `api_client.py` stateless, isolating pure validators/loaders in `dashboard/utils/`, and caching static `reports/evaluation/` reads via `@st.cache_data`).

---

## 3. Proposed Modular Dashboard Structure

```text
dashboard/
├── __init__.py
├── app.py                     # Entry point, multipage navigation, sidebar API config & health indicator
├── config.py                  # Configurable API base URL (env/YAML), timeouts, artifact paths
├── api_client.py              # Pure Python httpx client for all 5 FastAPI endpoints + error mapping
├── utils/
│   ├── __init__.py
│   ├── validators.py          # Strict CSV schema validation (no silent mutation of uploaded data)
│   ├── artifacts.py           # Read-only loader for reports/evaluation/final_test_results & explainability
│   └── formatting.py          # Risk-tier styling, metric formatting, threshold labels
├── components/
│   ├── __init__.py
│   ├── charts.py              # Reusable Plotly builders (SHAP bars, ROC/PR, CM, calibration, segments)
│   └── customer_form.py       # 19-feature input form + threshold selector (0.31, 0.50, 0.26)
└── pages/
    ├── __init__.py
    ├── overview.py            # Section A: Overview & API/Model status
    ├── single_prediction.py   # Sections B & C: Single prediction + on-demand SHAP explanation
    ├── batch_prediction.py    # Section D: CSV batch upload, validation, /predict/batch, export
    ├── model_performance.py   # Section E: Generalization (CV vs OOF vs Test), CM, calibration
    └── retention_intel.py     # Section F: Global SHAP drivers, high-risk segments, causal caveats

tests/
├── test_dashboard_client.py   # Mocked httpx Transport tests for api_client error/timeout handling
└── test_dashboard_utils.py    # CSV validation, non-mutation, and read-only artifact loader tests
```

---

## 4. API Integration & Configuration Design

- **Configurable API Base URL (`dashboard/config.py`):**
  - Resolution precedence: `CHURN_API_BASE_URL` environment variable → `dashboard.api_base_url` in `config/config.yaml` (e.g., `"http://127.0.0.1:8000"`) → configurable timeout (`request_timeout_sec: 15.0`, `explain_timeout_sec: 30.0`).
  - Never hardcode `localhost` or `127.0.0.1` inside page components or `api_client.py`.
- **Resilient `ChurnApiClient` (`dashboard/api_client.py`):**
  - Uses `httpx.Client(base_url=..., timeout=...)` (already installed in `venv`).
  - Handles and surfaces user-friendly diagnostics for:
    - **API Unavailable (`httpx.ConnectError` / `503 MODEL_UNAVAILABLE`):** Clear offline/degraded banner; single/batch/explain forms disable submission gracefully while read-only Performance & Retention pages remain viewable from `reports/evaluation/`.
    - **Request Timeout (`httpx.TimeoutException`):** Distinct timeout alert suggesting retry or smaller batch size.
    - **Validation Errors (`422 VALIDATION_ERROR`, `413 PAYLOAD_TOO_LARGE`):** Parses `error.code`, `error.message`, and `error.details` (`field` + `reason`) into structured inline feedback.
    - **Unexpected Response Formats (`json.JSONDecodeError`, missing `isSuccess`/`data` keys):** Caught and surfaced as a safe transport error without crashing the Streamlit session.
    - **Empty Results:** Handled explicitly with informational empty-state messages rather than indexing empty lists.

---

## 5. Dependencies & Implementation Sequence (Next Phase)

### Proposed Dependencies (Not Installed in Execution 013)
- `streamlit`
- `plotly`
*(Already available in `venv`: `httpx==0.29.0`, `pandas==3.1.1`, `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`.)*

### Implementation Sequence (Execution 014+)
1. **Step 1:** Add `dashboard:` section to `config/config.yaml` (`api_base_url`, timeouts, default artifact paths) and add `CHURN_API_BASE_URL` to `.env.example`.
2. **Step 2:** Install `streamlit` and `plotly` in `venv` and update `requirements.txt` / `pyproject.toml`.
3. **Step 3:** Implement `dashboard/config.py`, `dashboard/api_client.py`, and `dashboard/utils/` (`validators.py`, `artifacts.py`, `formatting.py`) with full unit tests (`tests/test_dashboard_client.py`, `tests/test_dashboard_utils.py`).
4. **Step 4:** Implement `dashboard/components/` (`charts.py`, `customer_form.py`) and all multipage views under `dashboard/pages/`.
5. **Step 5:** Implement `dashboard/app.py`, verify end-to-end against live FastAPI (`uvicorn api.main:app`) + `streamlit run dashboard/app.py`, run `pytest`, and document usage.

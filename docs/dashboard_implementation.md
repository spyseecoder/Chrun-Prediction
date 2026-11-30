# Streamlit Dashboard Implementation Guide

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Execution ID:** 018<br>
**Scope:** Complete 6-page Streamlit + Plotly dashboard verified across end-to-end integration, session-state lifecycle, API outage/recovery, UI consistency, and repository hygiene QA.<br>

---

## 1. Dashboard Architecture & Project Structure

The dashboard is structured as a modular multipage Python package under `dashboard/`, communicating exclusively with FastAPI over HTTP (`ChurnApiClient`) and never loading `models/selected_model.joblib` directly:

```text
dashboard/
├── __init__.py
├── app.py                   # Entry point, page config, CSS injection, TTL-cached API checks, page routing
├── config.py                # YAML/env configuration loader and read-only Overview artifact loader
├── insights_loader.py       # Read-only evaluation & explainability CSV/JSON artifact loaders
├── state.py                 # Session-state initialization, persistence, and stale-result invalidation
├── batch_utils.py           # CSV parsing, schema validation, chunked batch submission, and CSV export helpers
├── api_client.py            # Reusable HTTPX client for /health, /model/info, /predict, /predict/batch, /explain
├── assets/
│   └── style.css            # Custom light workspace + dark navy sidebar + KPI card & status pill styling
├── components/
│   ├── __init__.py
│   ├── sidebar.py           # 6-item navigation, live API connectivity pill, manual cache refresh button
│   ├── metric_cards.py      # Styled KPI cards and status badges
│   └── charts.py            # Plotly charts (Overview, Gauge, SHAP, Batch, Model Performance, Retention Intelligence)
└── pages/
    ├── __init__.py
    ├── overview.py          # Implemented Overview page (Sections A–F)
    ├── customer_prediction.py # Implemented Customer Prediction page (19-feature form & POST /predict)
    ├── prediction_explanation.py # Implemented Explainability page (POST /explain & SHAP charts)
    ├── batch_prediction.py  # Implemented Batch Prediction page (CSV upload, validation, POST /predict/batch, export)
    ├── model_performance.py # Implemented Model Performance page (CV/Nested/OOF/Test comparison, calibration, generalization)
    └── retention_intelligence.py # Implemented Retention Intelligence page (SHAP, segments, cohorts, hypotheses)
```

---

## 2. Dependencies Added

Installed inside the existing Python `3.12.3` virtual environment (`requirements.txt` and `pyproject.toml`):
- `streamlit==1.67.0`
- `plotly==7.2.0`

*(Existing packages such as `httpx==0.29.0`, `pandas==3.1.1`, `numpy==2.5.5`, `pyyaml==6.0.4`, and `pytest==9.2.0` were reused without upgrading unrelated dependencies.)*

---

## 3. Configuration

Settings are centralized in `config/config.yaml` (`dashboard:` block) and `config/model_config.yaml` (`serving:` thresholds), with environment variable overrides documented in `.env.example`:
- `CHURN_API_BASE_URL` (overrides `dashboard.api_base_url`, default local `http://127.0.0.1:8000`)
- `CHURN_API_TIMEOUT_SEC` (overrides `dashboard.request_timeout_sec`, default `15.0`)
- `dashboard.title`: `"Customer Churn Prediction & Retention Intelligence"`
- `dashboard.layout`: `"wide"`
- `dashboard.explain_timeout_sec`: `30.0`
- `dashboard.health_cache_ttl_sec`: `15`
- `dashboard.max_upload_bytes`: `5242880` (`5.00 MB` CSV upload cap)
- `dashboard.max_upload_rows`: `10000` (maximum rows per batch session)
- `serving.max_batch_size`: `1000` (maximum records per FastAPI `/api/v1/predict/batch` request)
- `serving.max_request_body_bytes`: `1048576` (`1.00 MB` HTTP body cap enforced by FastAPI middleware)

---

## 4. API Integration & Resilience

- `ChurnApiClient` (`dashboard/api_client.py`) uses `httpx.Client` to call:
  - `GET /api/v1/health`
  - `GET /api/v1/model/info`
  - `POST /api/v1/predict` (prepared for Customer Prediction phase)
  - `POST /api/v1/predict/batch` (prepared for Batch Prediction phase)
  - `POST /api/v1/explain` (prepared for Explainability phase)
- **Envelope & Fault Handling:** Validates `{status_code, isSuccess, data|error}` and maps `httpx.ConnectError` (`API_UNAVAILABLE`), `httpx.TimeoutException` (`REQUEST_TIMEOUT`), non-JSON responses (`INVALID_RESPONSE`), malformed envelopes (`INVALID_ENVELOPE`), and API errors into structured `ApiResult` objects.
- **Offline Graceful Degradation:** When FastAPI is offline or degraded (`503`), the Overview page displays an explicit connection warning, keeps live API status clearly separated as unavailable, and continues rendering static holdout test evaluation metrics from `reports/evaluation/final_test_results/final_evaluation_summary.json`.
- **Rerun Caching:** `@st.cache_data(ttl=15)` caches `/health` and `/model/info` calls across Streamlit reruns; a **Refresh API Status** button in the sidebar clears the cache on demand.

---

## 5. Navigation & Overview Components

### Sidebar Navigation
1. **Overview** *(Implemented)*
2. **Customer Prediction** *(Implemented)*
3. **Explainability** *(Implemented)*
4. **Batch Prediction** *(Implemented)*
5. **Model Performance** *(Implemented)*
6. **Retention Intelligence** *(Implemented)*

### Overview Page Sections
- **Header & Connectivity Badge:** Product title, description, and live API connectivity badge.
- **Live Model & API Status:** Displays `api_status`, `model_loaded`, `model_type`, `calibration_method`, `expected_feature_count`, and `primary_threshold` retrieved from `/health` and `/model/info`.
- **Final Holdout Test KPIs (`n = 1,409`):** Verified directly from `final_evaluation_summary.json` (`ROC-AUC: 0.8481`, `Average Precision: 0.6613`, `F1 @ 0.31: 0.6463`, `Recall @ 0.31: 0.7914`, `Balanced Accuracy @ 0.31: 0.7769`, `Brier Score: 0.1350`).
- **Holdout Test Churn Distribution:** `374` churned (`26.54%`) vs. `1,035` retained (`73.46%`) in the 20% holdout test split (`n = 1,409`), clearly separated from full-dataset counts.
- **Threshold Reference Table:** Compares approved thresholds (`0.31` primary, `0.50` default reference, `0.26` secondary) and explains precision-recall trade-offs.
- **Plotly Visualizations:** Holdout churn distribution donut chart, final holdout performance summary bar chart, and confusion matrix heatmap at `t = 0.31` (`TP=296, FP=246, TN=789, FN=78`).

### Customer Prediction Page (`dashboard/pages/customer_prediction.py`)
- **Schema & Vocabulary Discovery:** Calls `GET /api/v1/model/info` to obtain `expected_features` and `categorical_vocabularies` authoritatively from `ModelManager`, guaranteeing alignment with the serving pipeline without loading `models/selected_model.joblib`.
- **19-Feature Grouped Form:** Organizes all 19 input features into **1. Demographics**, **2. Subscribed Services**, and **3. Account & Billing** sections using unselected placeholders (`index=None`, empty `TotalCharges` permitted only when `tenure == 0` in line with preprocessing conventions) to avoid silent default bias.
- **Validation & State Management (`dashboard/state.py`):** `validate_customer_form_inputs` enforces strict numerical bounds (`SeniorCitizen in {0, 1}`, `tenure >= 0`, `MonthlyCharges > 0`, `TotalCharges >= 0` when `tenure > 0`) and categorical membership before calling `POST /api/v1/predict`. Form inputs persist across navigation, **Reset Form** clears form and downstream results, and `invalidate_stale_results` clears stored prediction/explanation outputs whenever current form inputs or selected threshold diverge from the last submission.
- **Approved Threshold Selection & Result Display:** Supports only the approved operating thresholds (`0.31` primary OOF max-F1, `0.50` default reference, `0.26` OOF balanced accuracy) with precision/recall trade-off guidance, a Plotly probability gauge chart (`build_probability_gauge_chart`) displaying threshold and risk-band cues, a non-color-only text risk badge (`High`, `Moderate`, `Low`), and probabilistic interpretation notes.

### Explainability Page (`dashboard/pages/prediction_explanation.py`)
- **Zero Re-Entry Session Reuse:** Reads `last_submitted_payload`, `last_submitted_threshold`, and `prediction_result` from `st.session_state` and calls `POST /api/v1/explain` (with `top_k` configurable from `1` to `19`, default `8`, plus an explicit **Refresh Explanation** button).
- **SHAP Log-Odds Visualization & Driver Split:** Renders a diverging horizontal Plotly bar chart (`build_shap_contribution_chart`) sorted by magnitude, splits drivers via `parse_explanation_features` into **Positive Contributions (`increases_churn_score`)** and **Negative Contributions (`decreases_churn_score`)** tables, displays `base_log_odds`, `total_raw_log_odds`, `method`, `output_space`, and `explanation_scope`, and explicitly warns that TreeSHAP values represent additive **raw XGBoost log-odds** averaged across the 5 cross-validation folds—whereas the final probability comes from **isotonic calibration** and therefore log-odds are not direct percentage or calibrated probability deltas.

### Batch Prediction Page (`dashboard/pages/batch_prediction.py` & `dashboard/batch_utils.py`)
- **Batch Upload Workflow & Session Persistence:** `st.file_uploader` accepts a UTF-8 CSV file (`max_upload_bytes = 5,242,880`, `max_upload_rows = 10,000`), displays filename, record count, column count, and file size, and persists the parsed DataFrame plus SHA-256 dataset signature across Streamlit page navigation (`STATE_BATCH_*` in `dashboard/state.py`). Ordinary reruns do not trigger API requests; inference runs only upon clicking **Run Batch Prediction** / **Re-run Batch Prediction**, and **Reset Batch Workspace** clears all cached upload and prediction state.
- **CSV Requirements & Schema Validation:** `parse_uploaded_csv` reads raw cells as unmutated strings (`dtype=str`, `keep_default_na=False`) without altering the original file or silently imputing/stripping values. `validate_batch_dataframe` validates against the authoritative schema retrieved from `GET /api/v1/model/info`, distinguishing:
  - Missing required 19 model feature columns (`missing_columns`).
  - Unexpected additional columns beyond the 19 features and optional `customerID` (`unexpected_columns`, rejected without silent removal).
  - Missing cell values (`missing_cell_issues`; blank `TotalCharges` is permitted strictly when `tenure == 0` in parity with `CustomerFeaturesRequest`).
  - Invalid numerical types (`SeniorCitizen` in `{0, 1}`, non-negative integer `tenure`, finite `MonthlyCharges > 0`, finite `TotalCharges >= 0`) and unsupported categories (`invalid_value_issues`).
  - Duplicate rows (`duplicate_row_numbers`) and duplicate IDs (`duplicate_id_row_numbers`), flagged clearly without removing rows.
  - Empty files/datasets, unsupported encodings (`UNSUPPORTED_ENCODING`), duplicate CSV headers (`DUPLICATE_HEADERS`), and oversized uploads (`OVERSIZED_FILE` / > `max_upload_rows`).
- **Customer ID Handling:** If `customerID` is present in the uploaded CSV, it is preserved locally in `results_df` and the exported CSV without logging raw IDs and strictly excluded from API payloads. If `customerID` is omitted (or blank on a specific row), deterministic `ROW_0001`-style references are generated for local traceability without fabricating customer data.
- **Threshold Selection & Batch API Integration:** Supports only approved operating thresholds (`0.31` primary, `0.50` default reference, `0.26` secondary) and invalidates cached batch predictions whenever threshold or uploaded dataset changes. `partition_batches` + `submit_batch_predictions` invoke `POST /api/v1/predict/batch?threshold=...` sequentially in ordered chunks respecting both `max_batch_size` (`1,000` records) and `max_request_body_bytes` (`1,048,576` bytes), aligning returned `index` items strictly to original row order.
- **Error Handling (All-or-Nothing Batch Integrity):** Transport timeouts (`REQUEST_TIMEOUT`), connection failures (`API_UNAVAILABLE`), malformed envelopes (`INVALID_ENVELOPE`), oversized HTTP payloads (`413`), and Pydantic validation errors (`422`) halt submission and display exact submitted vs. succeeded vs. failed record counts alongside the failed batch number and 1-based row range (`failed_row_range`)—never inventing partial-success row predictions or exposing internal tracebacks.
- **Result Interpretation, Analytics & Download:** Displays verified KPIs (`Total Submitted`, `Successfully Predicted`, `Predicted Churn`, `Predicted Retention`, `High`/`Moderate`/`Low` counts, `Mean Churn Prob.`), predicted risk-group summary table, Plotly charts (`build_batch_outcome_chart`, `build_batch_risk_distribution_chart`, `build_batch_probability_histogram`), risk/outcome filters, and a CSV download button (`build_download_dataframe`) preserving `row_reference`, optional `customerID`, original unmutated input columns, and prediction fields (`churn_probability`, `predicted_class`, `risk_category`, `applied_threshold`) in exact original row order. All views explicitly warn that outputs are model predictions rather than observed churn outcomes.

### Model Performance Page (`dashboard/pages/model_performance.py` & `dashboard/insights_loader.py`)
- **Zero Model / Zero Unnecessary API Inference:** Reads pre-computed artifacts strictly from disk under `reports/evaluation/` and `reports/evaluation/final_test_results/` without calling `ChurnApiClient` prediction/metadata endpoints or loading `models/selected_model.joblib`. Handles missing required or optional files cleanly.
- **Final Holdout Test Overview (`n = 1,409`):** Displays verified unseen test metrics (`ROC-AUC: 0.8481`, `PR-AUC: 0.6613`, `F1 @ 0.31: 0.6463`, `Recall @ 0.31: 0.7914`, `Balanced Accuracy @ 0.31: 0.7769`, `Brier Score: 0.1350`, `Log Loss: 0.41428`, `ECE: 0.02804`).
- **Evaluation Methodology Distinctions:** Separates **Baseline 5-Fold CV (`n = 5,634`)**, **Hyperparameter-Optimized 5-Fold CV (`n = 5,634`)**, **Nested 5×5 Stratified CV (`n = 5,634`)**, **Nested OOF Calibration (`n = 5,634`)**, and **Final Unseen Holdout Test (`n = 1,409`)** across dedicated comparison tabs and Plotly charts with mean ± SD error bars (`build_methodology_model_comparison_chart`) so metrics from different validation protocols are never mixed into one misleading ranking.
- **Threshold & Confusion Matrix Interpretation:** Visualizes read-only final test metrics across pre-selected thresholds (`0.50`, `0.31`, `0.26`) with 95% stratified bootstrap confidence intervals (`build_threshold_tradeoff_chart`) and side-by-side Plotly confusion matrices (`build_multi_threshold_confusion_chart`), detailing operational trade-offs (`TP`, `FP`, `TN`, `FN`).
- **Calibration & Generalization Interpretation:** Compares Nested OOF vs. Held-Out Test `Brier Score` (`0.13298` → `0.13500`), `Log Loss` (`0.41083` → `0.41428`), and `ECE` (`0.00900` → `0.02804`), renders the 10-bin reliability diagram from `calibration_bin_stats` (`build_calibration_curve_chart`), notes finite-sample variance and isotonic step-plateau limitations, and explains single-holdout generalization stability (`build_generalization_stage_chart`).

### Retention Intelligence Page (`dashboard/pages/retention_intelligence.py` & `dashboard/insights_loader.py`)
- **SHAP Interpretation (Global & Directional Raw Log-Odds):** Displays aggregated original-feature importance across all 19 features from `shap_global_importance_aggregated.csv` (`build_global_shap_importance_chart`) and signed encoded-feature direction from `shap_global_importance_encoded.csv` (`build_encoded_shap_direction_chart`). Explicitly distinguishes additive **TreeSHAP raw XGBoost log-odds** from **isotonic-calibrated probability deltas** and non-causal associations.
- **Segment Analysis (`retention_segment_analysis.csv`):** Displays all 18 evaluated customer segments comparing `Observed Churn Count` / `Observed Churn Rate (%)` against `Predicted Churn Count` / `Predicted Churn Rate (%)` at `t = 0.31` (`build_segment_churn_rate_chart`).
- **Privacy-Preserving Customer Cohorts (`customer_cohort_summary.csv`):** Summarizes `high_risk`, `moderate_risk`, and `low_risk` tiers alongside `TP`, `FN`, `FP`, and `TN` confusion outcome groups (`build_cohort_distribution_chart`) without exposing any raw customer IDs.
- **Recommendation Limitations (Non-Causal Hypotheses):** Presents structured retention attention areas grounded strictly in verified segment statistics and SHAP drivers, explicitly labeling every proposed action as an **untested hypothesis for A/B validation** rather than causal proof of churn reduction.

---

## 6. How to Run Locally

1. **Start the FastAPI serving backend** (Terminal 1):
   ```bash
   source venv/bin/activate && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```

2. **Start the Streamlit dashboard** (Terminal 2):
   ```bash
   source venv/bin/activate && python -m streamlit run dashboard/app.py --server.port 8501
   ```
   *(Optional: override the backend URL with `CHURN_API_BASE_URL=http://<host>:<port>`.)*

3. **Run the automated test suite:**
   ```bash
   source venv/bin/activate && python -m pytest
   ```

---

## 7. Known Limitations

- All six dashboard pages (**Overview**, **Customer Prediction**, **Explainability**, **Batch Prediction**, **Model Performance**, and **Retention Intelligence**) are now implemented; **Customer Prediction**, **Explainability**, and **Batch Prediction** require the FastAPI backend to be running, whereas **Model Performance** and **Retention Intelligence** operate purely on persisted read-only evaluation artifacts.
- Batch inference uses synchronous chunked `POST /api/v1/predict/batch` calls capped at `serving.max_batch_size` (`1,000` records per call) and `dashboard.max_upload_rows` (`10,000` rows per upload) without background job queuing or batch SHAP explanations.
- Uploaded CSV files with extra unexpected columns (for example, raw target labels like `Churn`) are rejected rather than silently stripped; users must include only the 19 required model features and optional `customerID`.
- Static **Overview**, **Model Performance**, and **Retention Intelligence** views depend on pre-generated artifacts under `reports/evaluation/` and represent a single static holdout evaluation (`n = 1,409`) with observational (non-causal) SHAP insights.
- Sidebar API readiness uses a 15-second `@st.cache_data` TTL (`dashboard.health_cache_ttl_sec`); after restarting a stopped FastAPI server, click **Refresh API Status** in the sidebar to clear the cache immediately rather than waiting for TTL expiration.

---

## 8. Integration QA, Fault Handling & Warning Status (Execution 018)

- **Integration & QA Test Coverage (`tests/test_dashboard_qa.py`):** Verifies six-page navigation consistency, API startup outage vs. static page availability, post-outage recovery via **Refresh API Status**, mid-session Explainability timeouts and refresh recovery, failed batch all-or-nothing handling, widget-key reset behavior, zero `joblib` imports across `dashboard/`, and zero unnecessary `/model/info` requests on static pages.
- **API Outage & Recovery Behaviour:** When FastAPI is unreachable (`API_UNAVAILABLE`), **Overview**, **Model Performance**, and **Retention Intelligence** remain usable on persisted static artifacts while **Customer Prediction**, **Explainability**, and **Batch Prediction** surface clear connection errors without crashing or dropping active inputs.
- **Cross-Page Session-State & Reset Behaviour:** Form and uploaded batch datasets persist across navigation (`dashboard/state.py`). Both **Reset Form** (`STATE_FORM_RESET_COUNTER`) and **Reset Batch Workspace** (`STATE_BATCH_UPLOADER_KEY`) increment versioned widget keys so Streamlit resets widget selections and file-uploader state alongside session dictionaries. Uploading an unchanged CSV skips redundant re-validation via SHA-256 signature matching.
- **Defects Resolved in QA:**
  1. Versioned widget keys on single-customer form inputs and batch `st.file_uploader` so Reset controls clear active widget selections rather than repopulating stale values on rerun.
  2. Added dedicated `"info"` status pill variant (`status-info`) in `dashboard/components/metric_cards.py` and `dashboard/assets/style.css` so Model Performance and Retention Intelligence headers do not fall back to amber warning styling.
  3. Added responsive word wrapping (`overflow-wrap: anywhere`) and card spacing on `.kpi-value` / `.kpi-card` in `dashboard/assets/style.css` for narrower viewports and long filenames.
- **Outstanding Dependency Warning:** `starlette==1.10.0` (via `fastapi==0.165.0`) emits `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` when running `tests/test_api.py`. Because `httpx==0.29.0` works cleanly with all `TestClient` API integration tests and runtime dashboard calls do not import `TestClient`, dependencies remain unchanged to avoid speculative package upgrades.

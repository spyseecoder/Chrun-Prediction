# Dashboard Functional & API Requirements

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Execution ID:** 013<br>
**API Contract Reference:** [docs/api_contract.md](api_contract.md)<br>

---

## 1. Global Non-Functional & Integration Rules

1. **Zero Direct Model Access:** The dashboard must never load `models/selected_model.joblib`, `models/preprocessing_pipeline.joblib`, or run local `predict_proba` / `TreeExplainer` calls. All inference and local SHAP explanations must go through FastAPI (`/api/v1/*`).
2. **No Data Mutation:** Uploaded batch CSV records must not be silently imputed, coerced, stripped, or altered by the dashboard. Any invalid values must be flagged to the user for correction (except `TotalCharges` blank/null when `tenure == 0`, which is validated and normalized server-side per the API contract).
3. **Threshold Fidelity:** Only the documented thresholds (`0.31` primary, `0.50` default reference, `0.26` secondary) may be selected when calling `/api/v1/predict`, `/api/v1/predict/batch`, or `/api/v1/explain`.
4. **Metric & Causal Integrity:** Distinguish Training/CV, Nested OOF, and Final Held-Out Test (`n = 1,409`) metrics explicitly; distinguish observational associations and raw-margin SHAP explanations from causal intervention claims.

---

## 2. Logical Dashboard Sections

### Section A: Overview
- **Purpose:** Executive entry view summarizing system readiness and validated model capabilities.
- **API Calls:** `GET /api/v1/health`, `GET /api/v1/model/info`
- **Artifacts Displayed (Read-Only):** `reports/evaluation/final_test_results/final_evaluation_summary.json`
- **Displayed Elements:**
  - Project title & purpose banner.
  - Live API connection status (`api_status`, `service_status`) and `model_loaded` badge.
  - Model metadata (`model_name`: `xgboost`, `model_type`: `CalibratedClassifierCV`, `calibration_method`: `isotonic`, `artifact_id`, `expected_feature_count`: `19`, `primary_threshold`: `0.31`, `supported_thresholds`).
  - Final unseen test headline KPIs (`n = 1,409`: `ROC-AUC = 0.8481`, `PR-AUC = 0.6613`, `Brier = 0.13500`, and at `t = 0.31`: `F1 = 0.6463`, `Recall = 0.7914`, `Precision = 0.5461`).

---

### Section B: Single Customer Prediction
- **Purpose:** Interactive scoring of an individual customer profile.
- **API Calls:** `POST /api/v1/predict?threshold={0.31|0.50|0.26}`
- **Displayed Elements:**
  - Structured 19-feature input form grouped logically into **Demographics** (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), **Services** (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), and **Account & Billing** (`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`).
  - Allowed threshold selector (`0.31` default, `0.50`, `0.26`).
  - Client-side pre-validation (required fields, valid ranges, non-negative numbers) plus server `422` validation feedback.
  - Result cards: `churn_probability` (`0.0000`–`1.0000` / `%`), `predicted_class` (`1 = Churn Risk`, `0 = Retained`), `risk_category` (`High` `>= 0.60`, `Moderate` `0.31–0.60`, `Low` `< 0.31`), and applied `threshold`.

---

### Section C: Prediction Explanation
- **Purpose:** Explain why the model scored a single customer as higher or lower churn risk.
- **API Calls:** `POST /api/v1/explain?threshold={0.31|0.50|0.26}&top_k={1..19}`
- **Displayed Elements:**
  - Synchronized prediction summary matching `/api/v1/predict` (`churn_probability`, `predicted_class`, `risk_category`, `threshold`).
  - Interactive horizontal bar chart of `top_features` sorted by `|contribution|`, distinguishing positive (`increases_churn_score`) and negative (`decreases_churn_score`) raw log-odds contributions.
  - Explicit methodology & scope callout displaying `method` (`TreeSHAP`), `output_space` (`raw_log_odds`), `calibrated_probability_explanation` (`false`), `base_log_odds`, `total_raw_log_odds`, and the verbatim `explanation_scope` notice: *"Underlying XGBoost raw-margin feature contributions; not direct explanations of isotonic-calibrated probabilities."*

---

### Section D: Batch Prediction
- **Purpose:** Score an uploaded CSV of customer records via the FastAPI batch endpoint.
- **API Calls:** `POST /api/v1/predict/batch?threshold={0.31|0.50|0.26}`
- **Workflow & Guardrails:**
  1. **CSV Upload & Pre-Flight Schema Validation (`dashboard/utils/validators.py`):**
     - Require non-empty CSV containing the exact 19 model feature columns (note: if an uploaded CSV includes an optional reference column such as `customerID` for the user's own tracking, either reject extra columns strictly or explicitly require a 19-column scoring CSV—recommended: require the exact 19 columns or preserve an optional non-model reference index solely client-side *only* after stripping it before the API call? Wait: per Section 3 "Do not silently modify uploaded customer data", the safest, most transparent policy is to validate exact column presence, display clear missing/extra column errors, enforce `1 <= row_count <= max_batch_size` (`1,000`), and never silently coerce/impute bad values!).
  2. **Batch Scoring:** Send `{"records": [...]}` to `POST /api/v1/predict/batch` and map returned `index`-aligned predictions back to the uploaded rows.
  3. **Outputs:**
     - Summary KPIs from `data.summary` (`count`, `predicted_churn_count`, `risk_category_counts`: `High`, `Moderate`, `Low`, `threshold`).
     - Interactive results table combining input rows + `churn_probability`, `predicted_class`, `risk_category`, and `threshold`.
     - Risk-tier bar chart and downloadable CSV export (`st.download_button`).

---

### Section E: Model Performance
- **Purpose:** Transparent presentation of frozen validation and unseen test evaluation metrics.
- **API Calls:** None (read-only from `reports/evaluation/final_test_results/` and `reports/evaluation/`).
- **Displayed Elements:**
  - **Stage Distinction Table (`generalization_comparison.csv`):** Clearly separated rows for `Baseline 5-Fold CV`, `Optimized 5-Fold CV`, `Nested 5×5 CV`, `Nested OOF Calibrated`, and `Final Unseen Test (n=1,409)`.
  - **Test Metrics by Pre-Selected Threshold (`test_metrics_by_threshold.csv` & `test_confidence_intervals.csv`):** Interactive selector across `0.50`, `0.31`, and `0.26` showing `ROC-AUC` (`0.8481`), `PR-AUC` (`0.6613`), `Accuracy`, `Precision`, `Recall`, `F1`, `Specificity`, `Balanced Accuracy`, and 95% stratified bootstrap CIs.
  - **Confusion Matrices (`test_confusion_matrices.csv`):** Interactive heatmap for `0.50`, `0.31`, and `0.26` showing `TP`, `FP`, `TN`, `FN`.
  - **Calibration Comparison (`test_calibration_comparison.csv` & `final_evaluation_summary.json`):** `Brier Score` (`0.13500` Test vs `0.13298` OOF), `Log Loss` (`0.41428` vs `0.41083`), `ECE` (`0.02804` vs `0.00900`), and reliability curve comparison (`calibration_bin_stats` / `17_final_test_calibration_curve.png`).

---

### Section F: Retention Intelligence
- **Purpose:** Surface model-explained drivers and high-risk segments for retention planning.
- **API Calls:** None (read-only from `reports/evaluation/explainability/` and `docs/retention_insights.md`).
- **Displayed Elements:**
  - **Global Churn Drivers (`shap_global_importance_aggregated.csv` & `shap_global_importance_encoded.csv`):** Ranked chart of top original features (`Contract`, `tenure`, `MonthlyCharges`, `InternetService`, `OnlineSecurity`, `PaymentMethod`, `TechSupport`, `TotalCharges`) with raw log-odds impact direction.
  - **High-Risk Customer Segments (`retention_segment_analysis.csv`):** Interactive table & bar chart comparing predicted churn rate (`t = 0.31`), actual churn rate, customer count, and mean SHAP across segments (e.g., `Month-to-month + Fiber optic`, `Fiber optic + No OnlineSecurity + No TechSupport`, `Month-to-month + Tenure <= 12 mo`, `Electronic check`).
  - **Test Cohort Breakdown (`customer_cohort_summary.csv`):** Risk tiers (`High`, `Moderate`, `Low`) and `TP`/`FP`/`TN`/`FN` characteristics.
  - **Retention Attention Areas & Epistemic Disclaimer:** Clearly separates observed correlations and SHAP associations from causal evidence, noting that proposed retention actions require controlled A/B testing to validate uplift.

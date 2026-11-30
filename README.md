# Customer Churn Prediction & Retention Intelligence

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20Isotonic%20Calibration-EB5B2B)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-1E3A8A)
![FastAPI](https://img.shields.io/badge/API-FastAPI%200.165-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)
![Upstream Repo License: Apache 2.0](https://img.shields.io/badge/Upstream%20Data%20Repo-IBM%20Apache%202.0-blue.svg)

An end-to-end, modular machine learning, explainability, model-serving, and analytics repository for predicting telecom customer churn and surfacing retention hypotheses.

---

## A. Project Introduction

### Business Problem
Customer attrition erodes recurring revenue in subscription businesses, while blanket retention discounts waste margin on customers who would stay anyway. Organizations need calibrated risk probabilities, transparent operating thresholds aligned with outreach capacity, and interpretable risk drivers to focus retention experiments.

### Main Objectives
1. **Leakage-Free Risk Modeling:** Engineer a reproducible `scikit-learn` / `XGBoost` pipeline where splitting, imputation, encoding, hyperparameter optimization, probability calibration, and threshold selection use training data only.
2. **Threshold & Calibration Discipline:** Evaluate Precision–Recall trade-offs (`PR-AUC`, `ROC-AUC`, `F1`, `Balanced Accuracy`) and calibrate raw scores via `CalibratedClassifierCV` (isotonic regression).
3. **Decoupled Serving & Visual Portal:** Serve frozen predictions and 5-fold `TreeSHAP` explanations exclusively via **FastAPI** REST endpoints while powering a six-page **Streamlit + Plotly** analytics and scoring application.
4. **Epistemic Rigor:** Separate training cross-validation from single-pass holdout evaluation, raw XGBoost log-odds SHAP values from calibrated probabilities, and observational associations from causal intervention claims.

---

## B. Visual Overview

All visualizations below come directly from persisted project outputs in `reports/figures/`:

| Exploratory Churn Distribution | Key Categorical Churn Rates |
|---|---|
| ![Churn Distribution](reports/figures/03_target_distribution.png) | ![Key Categorical Churn Rates](reports/figures/05_key_categorical_churn_rates.png) |

| Holdout ROC & Precision-Recall Curves | Holdout Confusion Matrices (`0.50`, `0.31`, `0.26`) |
|---|---|
| ![Final Holdout ROC and PR Curves](reports/figures/15_final_test_roc_pr_curves.png) | ![Final Holdout Confusion Matrices](reports/figures/16_final_test_confusion_matrices.png) |

| Global TreeSHAP Importance (Raw Log-Odds) | Retention Segment Comparison |
|---|---|
| ![Global SHAP Importance](reports/figures/19_global_shap_importance.png) | ![Retention Segment Analysis](reports/figures/24_retention_segment_analysis.png) |

---

## C. Project Architecture

```mermaid
flowchart LR
    RAW["data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv<br/>(7,043 rows x 21 cols)"] --> PREP["Preprocessing & Stratified Split<br/>(80% Train 5,634 / 20% Test 1,409)<br/>ColumnTransformer: 19 raw -> 45 encoded"]
    PREP --> PIPE["5-Fold CalibratedClassifierCV<br/>(Tuned XGBClassifier + IsotonicRegression)"]
    PIPE --> ART["Persisted Frozen Model<br/>models/selected_model.joblib<br/>(excluded from Git; regenerated locally)"]
    PREP --> EVAL["Evaluation & TreeSHAP Reports<br/>reports/evaluation/ & reports/figures/"]
    ART --> API["FastAPI Model Serving API<br/>/health, /model/info, /predict,<br/>/predict/batch, /explain"]
    API --> UI["Streamlit 6-Page Dashboard<br/>Overview, Customer Prediction, Explainability,<br/>Batch Prediction"]
    EVAL --> UI_STATIC["Streamlit Static Insights<br/>Overview, Model Performance,<br/>Retention Intelligence"]
```

---

## D. Methodology

The project executes in strictly ordered, decoupled stages across [notebooks/](notebooks/) and [src/churn_prediction/](src/churn_prediction/):

1. **Data Understanding ([01_data_understanding.ipynb](notebooks/01_data_understanding.ipynb), [docs/dataset_quality_assessment.md](docs/dataset_quality_assessment.md)):** Inspected `7,043` records × `21` columns (`5,174` / `73.46%` retained vs. `1,869` / `26.54%` churned; `2.77 : 1` imbalance), identifying `11` whitespace-only `TotalCharges` entries matching `tenure == 0` (`Churn == "No"`).
2. **Exploratory Data Analysis ([02_exploratory_data_analysis.ipynb](notebooks/02_exploratory_data_analysis.ipynb), [docs/eda_findings.md](docs/eda_findings.md)):** Strongest empirical churn associations appear in `Month-to-month` contracts (`42.71%`), `Electronic check` payments (`45.29%`), `Fiber optic` internet (`41.89%`), low `tenure`, higher `MonthlyCharges`, and missing `OnlineSecurity` / `TechSupport`.
3. **Preprocessing & Splitting ([03_data_preprocessing.ipynb](notebooks/03_data_preprocessing.ipynb)):** Stratified `80/20` split (`random_state=42`: `5,634` train / `1,409` unseen test), excluding `customerID`, setting `TotalCharges = 0.0` strictly when `tenure == 0`, and fitting `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`, `19 -> 45` features) strictly on training folds.
4. **Baseline Models ([04_model_experimentation.ipynb](notebooks/04_model_experimentation.ipynb)):** 5-Fold Stratified CV (`n = 5,634`, `t = 0.50`) across 7 pipelines (`LogisticRegression` `PR-AUC 0.6617`, `XGBClassifier` `0.6288`, `RandomForestClassifier` `0.6106`, etc.).
5. **Hyperparameter Optimization ([05_hyperparameter_optimization.ipynb](notebooks/05_hyperparameter_optimization.ipynb)):** `RandomizedSearchCV` (`n_iter=30`, `scoring=average_precision`, 5 folds on `n = 5,634`) raised `XGBClassifier` mean CV `PR-AUC` from `0.6288` to `0.6699` (`ROC-AUC 0.8480`).
6. **Nested Cross-Validation ([06_threshold_optimization.ipynb](notebooks/06_threshold_optimization.ipynb)):** Nested 5×5 Stratified CV (`n = 5,634` outer folds) confirmed `XGBClassifier` (`PR-AUC 0.6712 ± 0.0209`, `ROC-AUC 0.8496 ± 0.0124`).
7. **Probability Calibration:** Compared uncalibrated, sigmoid, and isotonic calibration on Nested OOF predictions (`n = 5,634`); isotonic `XGBClassifier` achieved lowest Brier (`0.13298`) and Log Loss (`0.41083`).
8. **Threshold Selection:** Fixed operating thresholds from OOF predictions **prior to holdout scoring**: **`0.31`** (primary OOF max F1), **`0.50`** (default reference), and **`0.26`** (secondary OOF balanced accuracy).
9. **Final Holdout Evaluation ([07_final_model_evaluation.ipynb](notebooks/07_final_model_evaluation.ipynb), [docs/final_model_evaluation.md](docs/final_model_evaluation.md)):** Single-pass validation on the untouched `20%` test split (`n = 1,409`).
10. **Explainability ([08_model_explainability.ipynb](notebooks/08_model_explainability.ipynb), [docs/model_explainability.md](docs/model_explainability.md)):** 5-fold ensemble `TreeSHAP` aggregated from `45` encoded indicators back to `19` original predictors (`Contract`, `tenure`, `MonthlyCharges`, `InternetService`, `OnlineSecurity` lead mean `|SHAP|`).
11. **FastAPI Model Serving ([api/](api/), [docs/api_contract.md](docs/api_contract.md)):** Implemented typed Pydantic v2 validation, vectorized scoring, atomic batch inference (`max 1,000` records / `1 MiB`), and startup-cached `TreeSHAP` explanations.
12. **Streamlit Dashboard ([dashboard/](dashboard/), [docs/dashboard_implementation.md](docs/dashboard_implementation.md)):** Six-page analytics and prediction portal backed exclusively by FastAPI for live inference and static evaluation CSV/JSON artifacts for reporting.

---

## E. Final Holdout Test Performance (`n = 1,409`)

The figures below reflect the single-pass **final holdout test evaluation** (`374` churned, `1,035` retained; untouched during training, tuning, calibration, and threshold selection) from [final_evaluation_summary.json](reports/evaluation/final_test_results/final_evaluation_summary.json):

- **ROC-AUC:** `0.8481` (95% bootstrap CI `[0.8264, 0.8674]`)
- **PR-AUC (Average Precision):** `0.6613` (95% bootstrap CI `[0.6176, 0.7039]`)
- **F1 at Threshold `0.31`:** `0.6463`
- **Recall at Threshold `0.31`:** `0.7914` (`296 / 374` churners flagged)
- **Balanced Accuracy at Threshold `0.31`:** `0.7769`
- **Brier Score:** `0.13500`
- **Log Loss:** `0.41428`

| Threshold Role | Threshold | Accuracy | Precision | Recall | F1 | Specificity | Balanced Acc | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default Reference | `0.50` | `0.8006` | `0.6486` | `0.5428` | `0.5910` | `0.8937` | `0.7183` | `203` | `110` | `925` | `171` |
| **Primary (OOF Max F1)** | **`0.31`** | `0.7700` | `0.5461` | `0.7914` | **`0.6463`** | `0.7623` | **`0.7769`** | `296` | `246` | `789` | `78` |
| Secondary (OOF Balanced Acc) | `0.26` | `0.7523` | `0.5214` | `0.8128` | `0.6353` | `0.7304` | `0.7716` | `304` | `279` | `756` | `70` |

> Holdout performance measures historical generalization on one static split and does not guarantee future business performance under shifting customer populations or interventions.

---

## F. Dashboard Features (6 Pages)

1. **Overview:** Live FastAPI connection badge, model metadata (`/model/info`), holdout KPI cards (`n = 1,409`), threshold trade-off table, and Plotly evaluation visuals (degrades gracefully on static metrics when API is offline).
2. **Customer Prediction:** Grouped 19-feature profile form with authoritative categorical options sourced from `GET /api/v1/model/info`, unselected placeholders, strict pre-validation, approved thresholds (`0.31`, `0.50`, `0.26`), probability gauge, risk badge (`High`/`Moderate`/`Low`), and full widget reset.
3. **Explainability:** Reuses the active prediction without re-entry via session state, calls `POST /api/v1/explain`, renders signed `TreeSHAP` raw XGBoost log-odds contributions (`top_k` `1`–`19`), and splits risk-increasing vs. retention drivers.
4. **Batch Prediction:** UTF-8 CSV upload (`max 5 MiB` / `10,000` rows), strict validation without silent imputation or column stripping, local `customerID` / `ROW_0001` traceability excluded from FastAPI payloads, chunked inference (`<= 1,000` records/request), risk/outcome filters, Plotly analytics, and ordered CSV export.
5. **Model Performance:** Read-only validation explorer separating Baseline CV, Optimized CV, Nested 5×5 CV, OOF Calibration, and Final Holdout Test metrics alongside confusion matrices and the 10-bin calibration curve.
6. **Retention Intelligence:** Read-only explorer of 19-feature global SHAP importances, directional associations, 18 customer risk segments, anonymized risk/outcome cohorts (`High`/`Moderate`/`Low`, `TP`/`FP`/`TN`/`FN`), and non-causal A/B test hypotheses.

---

## G. Setup and Execution

### 1. Clone and Create Virtual Environment (`Python 3.12`)
```bash
git clone <repository-url>
cd customer-churn-prediction
python3.12 -m venv venv
source venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt
```
*(Optionally register `src/churn_prediction` in editable mode without altering pinned dependencies: `source venv/bin/activate && pip install -e . --no-deps`.)*

### 2. Verify Dataset & Environment Configuration
- The raw dataset is located at [data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) (`SHA-256: 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`).
- Optionally copy configuration defaults:
  ```bash
  cp .env.example .env
  ```

### 3. Reproduce Processed Data & Frozen Model Artifact
Because `.joblib` model binaries and processed splits (`data/processed/`) are excluded from Git, a fresh clone **must generate `models/selected_model.joblib` locally before starting FastAPI model inference or dashboard prediction endpoints**:
```bash
source venv/bin/activate && PYTHONPATH=src python -m jupyter nbconvert --to notebook --execute --inplace \
  notebooks/03_data_preprocessing.ipynb \
  notebooks/05_hyperparameter_optimization.ipynb \
  notebooks/06_threshold_optimization.ipynb
```
*(Or open Jupyter and execute notebooks `01` through `08` sequentially from `notebooks/`.)*

### 4. Start FastAPI Backend & Streamlit Dashboard
```bash
# Terminal 1 — FastAPI serving layer (OpenAPI docs at http://127.0.0.1:8000/docs)
source venv/bin/activate && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit 6-page dashboard (http://127.0.0.1:8501)
source venv/bin/activate && python -m streamlit run dashboard/app.py --server.port 8501
```

### 5. Run Automated Tests
```bash
source venv/bin/activate && python -m pytest
```
*(Requires local `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` and locally generated `models/selected_model.joblib` for raw-data and API/inference tests. [Makefile](Makefile) also provides `make venv`, `make install`, `make test`, and `make clean`.)*

---

## H. Limitations

- **Single Cross-Sectional Snapshot:** The IBM Telco dataset contains no signup, billing-cycle, or churn event timestamps; temporal drift and real-time seasonality are not measured.
- **Single Final Holdout Split:** Reported test performance (`n = 1,409`) comes from one stratified 20% holdout split rather than prospective longitudinal deployment data.
- **Non-Causal Explanations (`TreeSHAP`):** SHAP values quantify model-specific raw XGBoost log-odds attributions—not causal feature effects or calibrated probability deltas.
- **Hypothetical Recommendations:** Retention actions in [docs/retention_insights.md](docs/retention_insights.md) and the dashboard are hypotheses derived from observational correlations and are **not** proof that an intervention will prevent churn.
- **Analytical Demonstration Scope:** This project is an end-to-end analytical/engineering demonstration (no authentication, async queuing, or drift alerting) rather than a live validated production retention platform.

---

## License & Dataset Attribution

- **Project Software License:** Original code, notebooks, and documentation are licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Third-Party Dataset Attribution:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` is attributed to IBM and preserved unmodified from upstream repository [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`), which is licensed at the repository level under the **Apache License 2.0** (Copyright IBM; no separate dataset-specific license is documented upstream). See [NOTICE](NOTICE) and [data/README.md](data/README.md).

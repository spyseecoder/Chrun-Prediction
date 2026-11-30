# Customer Churn Prediction & Retention Intelligence

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20Isotonic%20Calibration-EB5B2B)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-1E3A8A)
![FastAPI](https://img.shields.io/badge/API-FastAPI%200.165-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)
![Upstream Repo License: Apache 2.0](https://img.shields.io/badge/Upstream%20Data%20Repo-IBM%20Apache%202.0-blue.svg)

**Repository:** [https://github.com/spyseecoder/Chrun-Prediction](https://github.com/spyseecoder/Chrun-Prediction) (`main` branch)

An end-to-end, modular machine learning, explainability, model-serving, and analytics repository for predicting telecom customer churn and surfacing retention hypotheses.

---

## A. Project Introduction

### Business Problem
Customer attrition erodes recurring revenue in subscription businesses, while blanket retention discounts waste margin on customers who would stay anyway. Organizations need calibrated churn risk probabilities, transparent operating thresholds aligned with outreach capacity, and interpretable risk drivers to focus retention experiments.

### Main Objectives
1. **Leakage-Free Risk Modeling:** Engineer a reproducible `scikit-learn` / `XGBoost` pipeline where splitting, imputation, encoding, hyperparameter optimization, probability calibration, and threshold selection use training data only.
2. **Threshold & Calibration Discipline:** Evaluate Precision–Recall trade-offs (`PR-AUC`, `ROC-AUC`, `F1`, `Balanced Accuracy`) and calibrate raw scores via `CalibratedClassifierCV` (isotonic regression).
3. **Decoupled Serving & Visual Portal:** Serve frozen predictions and 5-fold `TreeSHAP` explanations through **FastAPI** REST endpoints while powering a six-page **Streamlit + Plotly** analytics and scoring application.
4. **Epistemic Rigor:** Separate cross-validation stages from single-pass holdout evaluation, raw XGBoost log-odds SHAP values from calibrated probabilities, and observational associations from causal intervention claims.

---

## B. Visual Overview

All visualizations below come directly from persisted project figures in [reports/figures/](reports/figures/):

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

## C. Architecture & Repository Structure

### End-to-End Architecture

```mermaid
flowchart LR
    RAW["Raw Dataset<br/>data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv<br/>(7,043 rows x 21 cols)"]
    PREP["Preprocessing & 80/20 Split<br/>(5,634 Train / 1,409 Test)<br/>Zero-tenure rule + drop customerID"]
    TRANS["Feature Transformation<br/>ColumnTransformer inside Pipeline<br/>(19 raw predictors -> 45 encoded features)"]
    MOD["Experimentation & Optimization<br/>Baseline CV -> RandomizedSearchCV<br/>-> Nested 5x5 Stratified CV"]
    CAL["Probability Calibration<br/>5-Fold CalibratedClassifierCV<br/>(XGBClassifier + IsotonicRegression)"]
    THR["OOF Threshold Selection<br/>t = 0.31 (Primary F1), 0.50, 0.26"]
    FIN["Final Holdout Evaluation<br/>Untouched 20% Test Split (n = 1,409)"]
    SHAP["TreeSHAP Explainability<br/>5-Fold Raw XGBoost Log-Odds<br/>Aggregated to 19 Original Features"]
    ART["Frozen Model Binary<br/>models/selected_model.joblib<br/>(Generated locally; excluded from Git)"]
    API["FastAPI Inference Service<br/>/health, /model/info, /predict,<br/>/predict/batch, /explain"]
    UI_LIVE["Streamlit Live Views<br/>Overview, Customer Prediction,<br/>Explainability, Batch Prediction"]
    UI_STATIC["Streamlit Static Insights<br/>Overview, Model Performance,<br/>Retention Intelligence"]

    RAW --> PREP --> TRANS --> MOD --> CAL --> THR
    CAL --> ART --> API --> UI_LIVE
    THR --> FIN --> UI_STATIC
    FIN --> SHAP --> UI_STATIC
    ART --> SHAP
```

### Repository Structure

```text
Chrun-Prediction/
├── api/                         # FastAPI application, Pydantic v2 schemas, routes (/health, /model/info, /predict, /predict/batch, /explain)
├── config/                      # Externalized paths, feature schema, CV/tuning/calibration/serving YAML configs
├── dashboard/                   # 6-page Streamlit + Plotly app, HTTPX client, CSV batch validation, session state
│   ├── components/              # Sidebar navigation, KPI metric cards, Plotly visualizations
│   └── pages/                   # Overview, Customer Prediction, Explainability, Batch Prediction, Model Perf, Retention
├── data/                        # Immutable raw CSV + attribution (processed/interim splits generated locally, gitignored)
├── docs/                        # Architecture, data dictionary, EDA, evaluation, SHAP, retention & API/dashboard specs
├── models/                      # selected_model_config.json (selected .joblib binaries generated locally, gitignored)
├── notebooks/                   # Ordered ML lifecycle notebooks 01 through 08
├── reports/                     # Persisted evaluation summaries, calibration/CV CSVs, explainability aggregates & PNG figures
├── src/churn_prediction/        # Modular Python package (data, models, explainability, utils)
├── tests/                       # 13 automated unit, API contract, inference, dashboard & QA integration test modules
├── .env.example                 # Safe non-secret environment variable template
├── LICENSE                      # MIT License (project source code & documentation)
├── NOTICE                       # Upstream IBM Apache License 2.0 attribution for the dataset
├── Makefile                     # Convenience targets (venv, install, test, clean)
├── pyproject.toml               # Build & pytest configuration (pythonpath = ["src"])
└── requirements.txt             # Python dependencies
```

---

## D. Methodology

The modeling and serving lifecycle runs in decoupled stages across [notebooks/](notebooks/) and [src/churn_prediction/](src/churn_prediction/):

1. **Data Understanding ([01_data_understanding.ipynb](notebooks/01_data_understanding.ipynb), [docs/dataset_quality_assessment.md](docs/dataset_quality_assessment.md)):** Inspected `7,043` records × `21` columns (`5,174` / `73.46%` retained vs. `1,869` / `26.54%` churned; `2.77 : 1` imbalance), identifying `11` whitespace-only `TotalCharges` entries coinciding strictly with `tenure == 0` (`Churn == "No"`).
2. **Exploratory Data Analysis ([02_exploratory_data_analysis.ipynb](notebooks/02_exploratory_data_analysis.ipynb), [docs/eda_findings.md](docs/eda_findings.md)):** Observed strong empirical churn associations with `Month-to-month` contracts (`42.71%` churn), `Electronic check` payments (`45.29%`), `Fiber optic` internet (`41.89%`), low `tenure`, higher `MonthlyCharges`, and lacking `OnlineSecurity` / `TechSupport`.
3. **Preprocessing & Splitting ([03_data_preprocessing.ipynb](notebooks/03_data_preprocessing.ipynb)):** Created an `80/20` stratified split (`random_state=42`: `5,634` train / `1,409` test), excluded `customerID`, mapped blank `TotalCharges` to `0.0` strictly when `tenure == 0`, and constructed the `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`, expanding `19` predictors to `45` encoded columns) fitted solely inside training folds.
4. **Baseline Models ([04_model_experimentation.ipynb](notebooks/04_model_experimentation.ipynb)):** Evaluated 7 pipelines via 5-Fold Stratified CV (`n = 5,634`, `t = 0.50`, [baseline_cv_summary.csv](reports/evaluation/baseline_cv_summary.csv)): `LogisticRegression` (`PR-AUC 0.6617`, `ROC-AUC 0.8462`), balanced `LogisticRegression` (`PR-AUC 0.6600`), `XGBClassifier` (`PR-AUC 0.6288`, `ROC-AUC 0.8246`), `RandomForestClassifier` (`PR-AUC 0.6106`), `DecisionTreeClassifier` (`PR-AUC 0.3744`), and `DummyClassifier` (`PR-AUC 0.2654`).
5. **Hyperparameter Optimization ([05_hyperparameter_optimization.ipynb](notebooks/05_hyperparameter_optimization.ipynb)):** `RandomizedSearchCV` (`n_iter=30`, `scoring=average_precision`, 5 folds on `n = 5,634`, [optimized_cv_summary.csv](reports/evaluation/optimized_cv_summary.csv)) improved `XGBClassifier` mean CV `PR-AUC` from `0.6288` to `0.6699` (`ROC-AUC 0.8480`), compared with tuned `RandomForest` (`0.6672`), balanced `RandomForest` (`0.6640`), `LogisticRegression` (`0.6622`), and balanced `LogisticRegression` (`0.6603`).
6. **Nested Cross-Validation ([06_threshold_optimization.ipynb](notebooks/06_threshold_optimization.ipynb)):** Nested 5×5 Stratified CV (`n = 5,634` outer folds, [nested_cv_summary.csv](reports/evaluation/nested_cv_summary.csv)) confirmed `XGBClassifier` (`PR-AUC 0.6712 ± 0.0209`, `ROC-AUC 0.8496 ± 0.0124`).
7. **Probability Calibration:** Compared uncalibrated, sigmoid, and isotonic calibration on Nested OOF predictions (`n = 5,634`, [calibration_comparison.csv](reports/evaluation/calibration_comparison.csv)); isotonic `XGBClassifier` achieved the lowest OOF Brier Score (`0.13298`) and Log Loss (`0.41083`), with `ECE = 0.00900`.
8. **Threshold Selection:** Selected fixed decision thresholds on OOF predictions prior to touching the holdout test split: **`0.31`** (Primary OOF max-F1), **`0.50`** (Default reference), and **`0.26`** (Secondary OOF balanced accuracy), alongside hypothetical cost curves in [business_cost_sensitivity.csv](reports/evaluation/business_cost_sensitivity.csv).
9. **Final Holdout Evaluation ([07_final_model_evaluation.ipynb](notebooks/07_final_model_evaluation.ipynb), [docs/final_model_evaluation.md](docs/final_model_evaluation.md)):** Single-pass evaluation on the untouched `20%` test split (`n = 1,409`).
10. **Explainability ([08_model_explainability.ipynb](notebooks/08_model_explainability.ipynb), [docs/model_explainability.md](docs/model_explainability.md)):** Computed 5-fold ensemble `TreeSHAP` explanations over raw XGBoost log-odds and summed dummy-level attributions back to the `19` original predictors (`Contract`, `tenure`, `MonthlyCharges`, `InternetService`, and `OnlineSecurity` rank highest globally).
11. **FastAPI Model Serving ([api/](api/), [docs/api_contract.md](docs/api_contract.md), [docs/api_implementation.md](docs/api_implementation.md)):** Exposes health, metadata, single prediction, atomic batch prediction (`max 1,000` records / `1 MiB`), and local TreeSHAP explanation endpoints.
12. **Streamlit Dashboard ([dashboard/](dashboard/), [docs/dashboard_implementation.md](docs/dashboard_implementation.md)):** Six-page analytics and prediction UI communicating exclusively with FastAPI for live inference and reading persisted artifacts for historical analysis.

---

## E. Final Holdout Test Performance (`n = 1,409`)

Metrics below are strictly from the single-pass **final holdout test evaluation** (`374` churned, `1,035` retained; untouched during training, tuning, calibration, and threshold selection) verified against [final_evaluation_summary.json](reports/evaluation/final_test_results/final_evaluation_summary.json) and [test_confidence_intervals.csv](reports/evaluation/final_test_results/test_confidence_intervals.csv):

- **ROC-AUC:** `0.8481` (95% bootstrap CI `[0.8264, 0.8674]`)
- **PR-AUC (Average Precision):** `0.6613` (95% bootstrap CI `[0.6176, 0.7039]`)
- **F1 at Threshold `0.31`:** `0.6463` (95% bootstrap CI `[0.6172, 0.6750]`)
- **Recall at Threshold `0.31`:** `0.7914` (`296 / 374` churners flagged; 95% CI `[0.7513, 0.8289]`)
- **Balanced Accuracy at Threshold `0.31`:** `0.7769` (95% CI `[0.7526, 0.8002]`)
- **Brier Score:** `0.13500` (95% CI `[0.12652, 0.14420]`)
- **Log Loss:** `0.41428` (95% CI `[0.39091, 0.43961]`)
- **ECE (10 bins):** `0.02804`

| Threshold Role | Threshold | Accuracy | Precision | Recall | F1 | Specificity | Balanced Acc | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default Reference | `0.50` | `0.8006` | `0.6486` | `0.5428` | `0.5910` | `0.8937` | `0.7183` | `203` | `110` | `925` | `171` |
| **Primary (OOF Max F1)** | **`0.31`** | `0.7700` | `0.5461` | `0.7914` | **`0.6463`** | `0.7623` | **`0.7769`** | `296` | `246` | `789` | `78` |
| Secondary (OOF Balanced Acc) | `0.26` | `0.7523` | `0.5214` | `0.8128` | `0.6353` | `0.7304` | `0.7716` | `304` | `279` | `756` | `70` |

> Holdout performance measures historical generalization on one static split and does not guarantee future business performance under shifting customer populations or interventions.

---

## F. Dashboard Features (6 Implemented Pages)

1. **Overview:** Live FastAPI readiness badge, model metadata (`GET /api/v1/model/info`), holdout KPI cards (`n = 1,409`), approved threshold trade-off summary, and Plotly visuals (degrades gracefully on static metrics when FastAPI is offline or degraded).
2. **Customer Prediction:** Grouped 19-feature profile form populated from `GET /api/v1/model/info`, unselected placeholders, strict validation (`TotalCharges` blank allowed only when `tenure == 0`), approved threshold selector (`0.31`, `0.50`, `0.26`), probability gauge, non-color-only risk badge (`High`/`Moderate`/`Low`), and versioned form reset.
3. **Explainability:** Reuses the active prediction without re-entry via session state, calls `POST /api/v1/explain`, visualizes signed `TreeSHAP` raw XGBoost log-odds drivers (`top_k` `1`–`19`), and distinguishes risk-increasing vs. retention factors.
4. **Batch Prediction:** Read-only UTF-8 CSV upload (`max 5 MiB` / `10,000` rows), strict validation without silent imputation or column stripping, local `customerID` / `ROW_0001` traceability excluded from FastAPI payloads, chunked submission (`<= 1,000` records/call), risk/outcome filters, Plotly analytics, ordered CSV download, and safe workspace reset.
5. **Model Performance:** Read-only validation explorer separating Baseline CV, Optimized CV, Nested 5×5 CV, OOF Calibration, and Final Holdout Test results alongside confusion matrices and the 10-bin calibration reliability curve.
6. **Retention Intelligence:** Read-only explorer of 19-feature global SHAP importances, signed encoded direction chart, 18-segment churn analysis, privacy-preserving risk/outcome cohorts (`High`/`Moderate`/`Low`, `TP`/`FP`/`TN`/`FN`), and non-causal A/B test hypotheses.

---

## G. Setup and Execution

All Python commands below follow the repository's virtual-environment convention (`source venv/bin/activate && python ...`).

### 1. Basic Installation (`Python 3.12`)
```bash
git clone https://github.com/spyseecoder/Chrun-Prediction.git
cd Chrun-Prediction
python3.12 -m venv venv
source venv/bin/activate && python -m pip install --upgrade pip && python -m pip install -r requirements.txt
```
- Optional environment overrides (`APP_ENV`, `LOG_LEVEL`, `CONFIG_PATH`, `MODEL_CONFIG_PATH`, `CHURN_API_BASE_URL`, `CHURN_API_TIMEOUT_SEC`):
  ```bash
  cp .env.example .env
  ```
- Raw dataset included at [data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) (`SHA-256: 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`).
- *(Note: `api.main` and `dashboard.app` automatically add `src/` to `sys.path`, and `pyproject.toml` sets `pythonpath = ["src"]` for `pytest`. For ad-hoc standalone scripts importing `churn_prediction`, either prefix `PYTHONPATH=src` or run `source venv/bin/activate && python -m pip install -e . --no-deps`.)*

### 2. Analytical Reproduction & Model Generation
Because `.joblib` model binaries, processed splits (`data/processed/`), and individual-level dumps (`oof_predictions.csv`, `test_predictions.csv`) are excluded by `.gitignore`, a fresh clone **must run the analytical pipeline sequentially in order** (`03` -> `04` -> `05` -> `06` to produce `models/selected_model.joblib` and `oof_predictions.csv`; followed by `07` -> `08` to regenerate `test_predictions.csv` and SHAP evaluation outputs):

```bash
source venv/bin/activate && PYTHONPATH=src python -m jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_data_understanding.ipynb \
  notebooks/02_exploratory_data_analysis.ipynb \
  notebooks/03_data_preprocessing.ipynb \
  notebooks/04_model_experimentation.ipynb \
  notebooks/05_hyperparameter_optimization.ipynb \
  notebooks/06_threshold_optimization.ipynb \
  notebooks/07_final_model_evaluation.ipynb \
  notebooks/08_model_explainability.ipynb
```
- Why sequential execution matters: `05` reads `baseline_cv_summary.csv`, `06` reads `optimized_experiments.json` and generates `models/selected_model.joblib` + `oof_predictions.csv`, `07` requires `models/selected_model.joblib` + `oof_predictions.csv` to generate `test_predictions.csv`, and `08` requires `models/selected_model.joblib` + `test_predictions.csv`.
- **Important note on FastAPI startup without the model artifact:** `api.main` handles `ModelLoadError` gracefully at startup so Uvicorn can still boot cleanly; however, without locally generated `models/selected_model.joblib`, `/api/v1/health`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`, and `/api/v1/explain` return `503 MODEL_UNAVAILABLE` (`service_status` unavailable / model not loaded).

### 3. Application Inference (FastAPI + Streamlit)
After generating `models/selected_model.joblib` locally:
```bash
# Terminal 1 — FastAPI serving layer (OpenAPI docs at http://127.0.0.1:8000/docs)
source venv/bin/activate && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit 6-page dashboard (http://127.0.0.1:8501)
source venv/bin/activate && python -m streamlit run dashboard/app.py --server.port 8501
```
*(The Streamlit app connects to `CHURN_API_BASE_URL` configured in `config/config.yaml` / `.env`, defaulting to `http://127.0.0.1:8000`.)*

### 4. Automated Test Suite
```bash
source venv/bin/activate && python -m pytest
```
- Inference and API contract tests (`tests/test_inference.py`, `tests/test_api.py`) require locally generated `models/selected_model.joblib`, and preprocessing integration tests (`tests/test_preprocessing.py`) require `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- Note on [Makefile](Makefile): `make venv`, `make install`, `make test`, and `make clean` are also provided (`make test` wraps `source venv/bin/activate && python -m pytest`).

---

## H. Limitations

- **Single Cross-Sectional Snapshot:** The IBM Telco dataset contains no signup, billing-cycle, or churn event timestamps; temporal drift and seasonality are unmeasured.
- **Single Final Holdout Split:** Final test metrics (`n = 1,409`) reflect one stratified 20% holdout split rather than prospective production monitoring.
- **Raw Log-Odds vs. Calibrated Probabilities (`TreeSHAP`):** SHAP values explain raw 5-fold XGBoost log-odds margins—not additive changes in isotonic-calibrated churn probability.
- **Observational Associations vs. Causality:** Neither SHAP attributions nor segment churn differences prove causal effects; retention actions in [docs/retention_insights.md](docs/retention_insights.md) and the dashboard are hypotheses for controlled A/B testing rather than proven churn-prevention levers.
- **Analytical Demonstration Scope:** No authentication, async batch job queues, or automated drift alerting are included; batch scoring is synchronous (`<= 1,000` records per API request).

---

## License & Dataset Attribution

- **Project Software License:** Source code, notebooks, and original documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Third-Party Dataset Attribution:** [data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) is attributed to **IBM** and preserved unmodified from upstream repository [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`), which is licensed at the repository level under the **Apache License 2.0** (Copyright IBM; no separate dataset-specific license is documented upstream). See [NOTICE](NOTICE) and [data/README.md](data/README.md).

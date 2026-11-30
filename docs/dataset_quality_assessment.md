# Dataset Quality Assessment

**Dataset:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`<br>
**Inspection Notebook:** [notebooks/01_data_understanding.ipynb](../notebooks/01_data_understanding.ipynb)<br>
**Assessment Scope:** Structural inspection only (pre-cleaning, pre-EDA, pre-modeling).

---

## 1. Dataset Dimensions

- **Rows (Records):** `7,043`
- **Columns (Fields):** `21`
- **Disk Size:** `970,457` bytes (~`0.93 MiB`)
- **In-Memory Footprint (`df.memory_usage(deep=True).sum()`):** `7,152,287` bytes (`6.82 MiB`)

---

## 2. Target Variable and Class Distribution

- **Target Column:** `Churn` (string categorical with `2` unique values)
- **Class Distribution:**
  - `No`: `5,174` records (`73.46%`)
  - `Yes`: `1,869` records (`26.54%`)
- **Imbalance Ratio:** Approximately `2.77 : 1` (`No` to `Yes`), indicating moderate class imbalance. Evaluation metrics should account for imbalance (e.g., PR-AUC, ROC-AUC, F1, precision/recall) rather than relying solely on accuracy.

---

## 3. Missing-Value Findings

- **Explicit Nulls (`isna()` / `isnull()`):** `0` missing values across all `21` columns when loaded with default `pd.read_csv()` settings.
- **Implicit Missing Values (Whitespace-Only Strings):**
  - `TotalCharges` contains **`11` whitespace-only records** (`" "`, `0.1562%` of rows).
  - All `11` records with blank `TotalCharges` simultaneously have `tenure == 0`, `MonthlyCharges > 0` (ranging from `19.70` to `80.85`), and `Churn == "No"`.
  - No other string columns contain whitespace-only entries.

---

## 4. Duplicate Findings

- **Full-Row Duplicates (`df.duplicated().sum()`):** `0`
- **Duplicate `customerID` Records (`df["customerID"].duplicated().sum()`):** `0` (`7,043` distinct IDs across `7,043` rows).

---

## 5. Potential Data Quality Issues

1. **Numeric Column Stored as String (`TotalCharges`):**
   - `TotalCharges` is parsed as string (`str` in pandas 3.1.1) because of the `11` whitespace-only strings (`" "`).
   - Downstream preprocessing must explicitly handle numeric conversion and define a consistent rule for `tenure == 0` records (e.g., imputation vs. exclusion) without causing training-serving skew.
2. **Binary Categorical Encoded as Integer (`SeniorCitizen`):**
   - `SeniorCitizen` is stored as `int64` (`0` and `1`), whereas all other binary demographic/service fields (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) use string labels (`Yes`/`No` or `Female`/`Male`).
   - Schema validation and preprocessing pipelines should explicitly treat `SeniorCitizen` as a binary categorical indicator rather than a continuous variable.
3. **Structural Dependencies / Redundant Category Levels:**
   - `MultipleLines == "No phone service"` coincides strictly with `PhoneService == "No"` (`0` mismatches).
   - `"No internet service"` in `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, and `StreamingMovies` coincides strictly with `InternetService == "No"` (`0` mismatches across all six columns).
   - One-hot encoding all levels naively will introduce structural collinearity across these dependent categories unless handled deliberately.
4. **Zero-Tenure Edge Case (`tenure == 0`):**
   - `11` customers have `tenure == 0` yet positive `MonthlyCharges` and blank `TotalCharges`. In a production retention pipeline, new/unbilled customers (`tenure == 0`) require clear business rules for `TotalCharges` at inference time.

---

## 6. Potential Leakage Risks Requiring Further Investigation

1. **Absence of Observation & Event Timestamps:**
   - The dataset provides a static snapshot without `signup_date`, `snapshot_date`, or `churn_date` columns.
   - It is not verifiable from the CSV alone whether `tenure`, `MonthlyCharges`, `TotalCharges`, or service flags were captured strictly *prior* to the churn decision/billing cutoff or *at/after* churn occurred.
2. **Identifier Leakage (`customerID`):**
   - `customerID` is a unique `XXXX-YYYYY` identifier (`7,043` unique values). It must be excluded from model features to prevent memorization or exploitation of any non-random ID generation or row-ordering pattern.
3. **Accumulated History & Prediction Horizon Alignment (`tenure`, `TotalCharges`):**
   - Both `tenure` and `TotalCharges` represent cumulative history up to the snapshot boundary. In deployment, if the model predicts future churn over a fixed horizon (e.g., next 30 days) while historical `TotalCharges` or `tenure` in the static dataset reflects post-window truncation or cancellation credits, target leakage or temporal mismatch could occur.
4. **Zero-Tenure Target Uniformity:**
   - All `11` records with `tenure == 0` (and blank `TotalCharges`) have `Churn == "No"`. Treating missing `TotalCharges` as a special indicator could artificially correlate with non-churn simply because newly onboarded customers have not completed a billing cycle yet.

---

## 7. Initial Observations

- The dataset contains `7,043` unique customer records with `19` candidate feature columns (`1` identifier `customerID`, `1` target `Churn`), spanning customer demographics (`4` columns), subscribed services (`9` columns), and contract/billing attributes (`6` columns).
- Numerical columns parsed directly as numbers (`tenure`: `0–72`, mean `32.37`; `MonthlyCharges`: `18.25–118.75`, mean `64.76`) and `TotalCharges` (non-blank numeric range `18.80–8684.80`, mean `2283.30`) show reasonable ranges with no negative values.
- These observations are purely descriptive; no bivariate associations or causal claims regarding drivers of churn are made at this stage.

# Exploratory Data Analysis (EDA) Findings

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Dataset:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` rows × `21` columns)<br>
**Notebook:** [notebooks/02_exploratory_data_analysis.ipynb](../notebooks/02_exploratory_data_analysis.ipynb)<br>

> **Epistemic Boundary:** Throughout this document, **Statistical / Empirical Findings** (metrics, test statistics, effect sizes, and observed proportions) are explicitly separated from **Business Interpretations / Hypotheses**. Observed associations do not establish causality.

---

## 1. Important Distributions

### Numerical Features
- **`tenure` (`n = 7,043`, range `0–72` months):**
  - Mean `32.37` months (`std = 24.56`), median `29.0` months (`IQR = 46.0`, `Q1 = 9.0`, `Q3 = 55.0`).
  - Mild positive skewness (`0.2395`) and strong negative excess kurtosis (`-1.3874`), reflecting a bimodal/U-shaped distribution with heavy concentrations near early tenure (`1` month, `n = 613`) and maximum tenure (`72` months).
- **`MonthlyCharges` (`n = 7,043`, range `18.25–118.75` monetary units):**
  - Mean `64.76` (`std = 30.09`), median `70.35` (`IQR = 54.35`, `Q1 = 35.50`, `Q3 = 89.85`).
  - Mild negative skewness (`-0.2205`) and negative kurtosis (`-1.2573`), driven by a lower-price cluster (`~18–26`, primarily phone-only / no-internet customers) and a broader higher-price cluster (`~70–110`, fiber/add-on subscribers).
- **`TotalCharges` (numeric-parsed `n = 7,032` non-blank rows, range `18.80–8,684.80` monetary units):**
  - Mean `2,283.30` (`std = 2,266.77`), median `1,397.48` (`IQR = 3,393.29`, `Q1 = 401.45`, `Q3 = 3,794.74`).
  - Right-skewed (`skewness = 0.9616`), as cumulative charges scale multiplicatively with tenure and monthly rate.

### Target (`Churn`) & Majority-Class Baseline
- **Retained (`No`):** `5,174` (`73.46%`)
- **Churned (`Yes`):** `1,869` (`26.54%`)
- **Imbalance Ratio:** `2.77 : 1`
- **Majority-Class Baseline Accuracy:** `73.46%` (always predicting `No`, yielding `0.00%` recall on `Churn = 'Yes'`). Accuracy alone is insufficient because churn prediction carries asymmetric misclassification costs and requires minority-class discrimination (ROC-AUC, PR-AUC, Recall, Precision, F1).

### Categorical Cardinality
- `customerID` has cardinality `7,043` (100% unique identifier).
- All 16 categorical feature columns have low cardinality (`2` to `4` levels): 6 binary (`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`), 9 three-level (`MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`), and 1 four-level (`PaymentMethod`).

---

## 2. Churn Patterns & Bivariate Observations

### Numerical Features vs. `Churn`
- **`tenure`:** Churned customers have substantially shorter tenure (median `10.0` months, `IQR = 2.0–29.0`, mean `17.98`) than retained customers (median `38.0` months, `IQR = 15.0–61.0`, mean `37.57`). Customers with `tenure == 1` (`n = 613`) exhibit a `61.99%` churn rate.
- **`MonthlyCharges`:** Churned customers have higher monthly charges (median `79.65`, mean `74.44`) than retained customers (median `64.43`, mean `61.27`).
- **`TotalCharges` (non-blank):** Churned customers have lower cumulative charges (median `703.55`, mean `1,531.80`) than retained customers (median `1,683.60`, mean `2,555.34`), reflecting shorter accumulated tenure rather than lower monthly rates.

### Categorical Features vs. `Churn`
- **`Contract`:** `Month-to-month` (`n = 3,875`, `55.02%` of base) has a **`42.71%`** churn rate vs. `11.27%` for `One year` (`n = 1,473`) and `2.83%` for `Two year` (`n = 1,695`).
- **`PaymentMethod`:** `Electronic check` (`n = 2,365`) has a **`45.29%`** churn rate vs. `19.11%` (`Mailed check`), `16.71%` (`Bank transfer (automatic)`), and `15.24%` (`Credit card (automatic)`).
- **`InternetService`:** `Fiber optic` (`n = 3,096`) has a **`41.89%`** churn rate vs. `18.96%` (`DSL`) and `7.40%` (`No` internet service).
- **Security & Support Add-Ons (`OnlineSecurity`, `TechSupport`, `OnlineBackup`, `DeviceProtection`):** Customers without `OnlineSecurity` (`41.77%`) or without `TechSupport` (`41.64%`) churn at nearly triple the rate of subscribers who have those add-ons (`14.61%` and `15.17%`, respectively).
- **Demographics & Billing:** `PaperlessBilling == 'Yes'` (`33.57%` vs. `16.33%`), `SeniorCitizen == 1` (`41.68%` vs. `23.61%`), `Partner == 'No'` (`32.96%` vs. `19.66%`), and `Dependents == 'No'` (`31.28%` vs. `15.45%`) show elevated churn rates. `gender` (`26.92%` Female vs. `26.16%` Male) and `PhoneService` (`26.71%` Yes vs. `24.93%` No) show minimal differences.

### Multivariate Segment Patterns
- **`Contract` × `InternetService`:** `Month-to-month` + `Fiber optic` (`n = 2,128`, `30.21%` of the entire dataset) exhibits a **`54.61%`** churn rate, accounting for `1,162` of the `1,869` total churned customers (`62.17%` of all churn). Conversely, `Two year` + `No` internet (`n = 638`) shows `0.78%` churn.
- **`tenure` Cohort × `Contract`:** Within `Month-to-month`, churn declines monotonically across tenure cohorts (`51.35%` at `0–12 mo`, `37.72%` at `13–24 mo`, `32.92%` at `25–48 mo`, `26.02%` at `49–72 mo`), while `Two year` contracts remain at `0.00%–3.33%` across all tenure bands.

---

## 3. Statistical Findings & Significant Associations

### Numerical Associations with `Churn` (`Yes=1, No=0`)
| Feature | Pearson $r$ | Spearman $\rho$ | Mann-Whitney $U$ | $p$-value | Rank-Biserial $r$ |
|---|---:|---:|---:|---:|---:|
| `tenure` (`n=7,043`) | `-0.3522` | `-0.3671` | `2,515,538.0` | `2.42e-208` | `-0.4797` |
| `MonthlyCharges` (`n=7,043`) | `+0.1934` | `+0.1847` | `6,003,125.5` | `3.31e-54` | `+0.2416` |
| `TotalCharges` (`n=7,032`) | `-0.1995` | `-0.2322` | `3,360,665.0` | `2.00e-84` | `-0.3035` |

### Categorical Associations with `Churn` (Chi-Square & Cramér's V)
- **Strongest categorical associations (Cramér's $V > 0.25$):**
  - `Contract`: $\chi^2 = 1184.60$, $p = 5.86\times 10^{-258}$, **$V = 0.4101$**
  - `OnlineSecurity`: $\chi^2 = 850.00$, $p = 2.66\times 10^{-185}$, **$V = 0.3474$**
  - `TechSupport`: $\chi^2 = 828.20$, $p = 1.44\times 10^{-180}$, **$V = 0.3429$**
  - `InternetService`: $\chi^2 = 732.31$, $p = 9.57\times 10^{-160}$, **$V = 0.3225$**
  - `PaymentMethod`: $\chi^2 = 648.14$, $p = 3.68\times 10^{-140}$, **$V = 0.3034$**
  - `OnlineBackup`: $\chi^2 = 601.81$, $p = 2.08\times 10^{-131}$, **$V = 0.2923$**
  - `DeviceProtection`: $\chi^2 = 558.42$, $p = 5.51\times 10^{-122}$, **$V = 0.2816$**
- **Moderate associations ($0.10 \le V \le 0.25$):** `StreamingMovies` ($0.2310$), `StreamingTV` ($0.2305$), `PaperlessBilling` ($0.1915$), `Dependents` ($0.1639$), `SeniorCitizen` ($0.1505$), `Partner` ($0.1501$).
- **Negligible / non-significant associations:** `MultipleLines` ($\chi^2 = 11.33$, $p = 0.0035$, $V = 0.0401$ — statistically significant only due to large $n$), `PhoneService` ($p = 0.3388$, $V = 0.0114$), and `gender` ($p = 0.4866$, $V = 0.0083$).

### Multicollinearity
- `TotalCharges` exhibits high correlation with `tenure` (Pearson $r = 0.8259$, Spearman $\rho = 0.8892$) and `MonthlyCharges` (Pearson $r = 0.6511$), and near-exact alignment with `tenure * MonthlyCharges` (Pearson $r = 0.999560$).
- Variance Inflation Factors (VIF): `TotalCharges` (`VIF = 9.53`), `tenure` (`VIF = 5.84`), `MonthlyCharges` (`VIF = 3.23`), confirming substantial linear redundancy for linear/parametric models.

---

## 4. Statistical Findings vs. Business Interpretations

- **Statistical Finding:** `Month-to-month` contracts, `Fiber optic` internet, `Electronic check` payments, absence of `OnlineSecurity`/`TechSupport`, high `MonthlyCharges`, and low `tenure` show the strongest statistical associations with `Churn`.
- **Business Interpretation (Hypotheses Requiring Causal/Domain Validation):**
  - High churn in `Month-to-month` + `Fiber optic` may reflect low switching friction paired with higher monthly price sensitivity or early service onboarding dissatisfaction, **not** necessarily that fiber optic service quality *causes* churn (confounded by contract length and pricing).
  - Higher churn among `Electronic check` payers may reflect manual billing friction or customer segment differences rather than the payment rail itself causing cancellation.
  - Lower churn among `OnlineSecurity` / `TechSupport` subscribers may reflect customer stickiness/engagement or self-selection by longer-tenure customers rather than direct protective causality.

---

## 5. Potential Outliers & Data Quality Observations

1. **Tukey 1.5×IQR Outlier Check:** `0` statistical outliers detected in `tenure`, `MonthlyCharges`, or valid `TotalCharges` under Tukey's 1.5×IQR fences.
2. **11 Whitespace-Only `TotalCharges` Records:**
   - Exactly `11` rows have `" "` in `TotalCharges`, matching `tenure == 0` (`100%` overlap; `Exact match = True`).
   - All `11` hold `One year` (`1`) or `Two year` (`10`) contracts, positive `MonthlyCharges` (`19.70–80.85`), and `Churn == 'No'`.
   - **Interpretation:** These appear to be legitimate newly onboarded customers prior to their first cumulative billing cycle rather than corrupted records.
3. **Structural Category Coupling:** `No phone service` (`MultipleLines`, `n=682`) matches `PhoneService == 'No'` (`0` mismatches), and `No internet service` (`n=1,526`) matches `InternetService == 'No'` across all 6 internet add-on columns (`0` mismatches).
4. **No Unexpected Whitespace/Case Issues:** No leading/trailing whitespace found in any other string column.

---

## 6. Feature-Level Observations & Potential Preprocessing Requirements

- **Drop Identifier:** Exclude `customerID` from model features to prevent memorization and identifier leakage.
- **`TotalCharges` Parsing & Imputation Strategy:** Parse `TotalCharges` from string to `float64`; define a consistent rule for `tenure == 0` (e.g., setting `TotalCharges = 0.0` or median imputation fit inside cross-validation folds) so training and inference behave identically.
- **Type Consistency:** Explicitly treat `SeniorCitizen` (`0`/`1` `int64`) as a categorical/binary indicator in preprocessing schemas.
- **Encoding & Collinearity Management:** Use `OneHotEncoder(handle_unknown="ignore")` (with `drop` or regularization for linear models) considering the redundant `"No internet service"` / `"No phone service"` categories.
- **Scaling & Multicollinearity:** Tree-based models (e.g., XGBoost, Random Forest) handle skewed/unscaled numerical features and `TotalCharges` collinearity naturally, whereas linear/distance models (e.g., Logistic Regression) will require feature scaling and multicollinearity awareness (`TotalCharges` VIF `9.53`).
- **Imbalance & Metric Selection:** Stratified train/test splitting and stratified CV should be used; evaluate with PR-AUC, ROC-AUC, Recall, Precision, F1, and threshold tuning rather than accuracy alone.

---

## 7. Limitations of the Analysis

- **Cross-Sectional Snapshot:** Without explicit signup, billing-cycle, or churn timestamps, temporal ordering cannot be verified from the CSV alone; potential snapshot/horizon leakage risks flagged in [dataset_quality_assessment.md](dataset_quality_assessment.md) remain open for domain confirmation.
- **Observational Data:** All tests (Chi-square, Mann-Whitney U, correlations) quantify unadjusted marginal associations and are subject to confounding (e.g., contract term, tenure, and service tier).
- **Synthetic/Sample Provenance:** As an IBM sample dataset, absolute churn rates and service mixes reflect the snapshot population and require recalibration before production deployment on live customer populations.

---

## 8. Generated Visualizations (`reports/figures/`)

1. [01_numerical_distributions.png](../reports/figures/01_numerical_distributions.png) — Histograms, KDEs, and box plots of `tenure`, `MonthlyCharges`, and non-blank `TotalCharges`.
2. [02_categorical_distributions.png](../reports/figures/02_categorical_distributions.png) — Frequency proportions across all 16 categorical features.
3. [03_target_distribution.png](../reports/figures/03_target_distribution.png) — `Churn` class counts and percentages (`73.46%` vs `26.54%`).
4. [04_numerical_vs_churn.png](../reports/figures/04_numerical_vs_churn.png) — Box plots and KDEs comparing `tenure`, `MonthlyCharges`, and `TotalCharges` by `Churn`.
5. [05_key_categorical_churn_rates.png](../reports/figures/05_key_categorical_churn_rates.png) — Churn rates across `Contract`, `PaymentMethod`, `InternetService`, `TechSupport`, `OnlineSecurity`, and `PaperlessBilling`.
6. [06_other_categorical_churn_rates.png](../reports/figures/06_other_categorical_churn_rates.png) — Churn rates across demographics and secondary service features.
7. [07_numerical_correlations.png](../reports/figures/07_numerical_correlations.png) — Pearson and Spearman correlation matrices for numerical features.
8. [08_segment_churn_heatmap.png](../reports/figures/08_segment_churn_heatmap.png) — Churn rate heatmap across `Contract` × `InternetService`.
9. [09_tenure_contract_segments.png](../reports/figures/09_tenure_contract_segments.png) — Churn rate across `tenure` cohorts and `Contract` types.

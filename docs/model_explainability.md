# Model Explainability Report

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Model Artifact:** `models/selected_model.joblib` (`CalibratedClassifierCV(method='isotonic', cv=StratifiedKFold(5))`)<br>
**Evaluation Set Explained:** Held-out test split (`n = 1,409`, decision threshold `t = 0.31`)<br>
**Notebook:** [notebooks/08_model_explainability.ipynb](../notebooks/08_model_explainability.ipynb)

---

## 1. Model Architecture & Calibration Considerations

Inspecting `models/selected_model.joblib` directly confirmed the following internal structure:
- Top-level estimator: `sklearn.calibration.CalibratedClassifierCV` (`method='isotonic'`, `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), containing **5 fitted fold wrappers** (`calibrated_classifiers_[0..4]`).
- Each fold wrapper holds:
  1. `estimator`: `Pipeline(steps=[('preprocessor', ColumnTransformer), ('classifier', XGBClassifier)])`, transforming `19` raw features into `45` encoded features (`4` unscaled numerical + `41` one-hot categorical indicators, excluding `customerID`).
  2. `calibrators`: `[IsotonicRegression]`, a non-parametric monotonic step function fitted on out-of-fold validation predictions within that training fold.
- Final predicted churn probabilities average `IsotonicRegression(sigmoid(raw_margin))` across the 5 fold wrappers.

### Critical Distinction: Raw Log-Odds SHAP vs. Calibrated Probabilities
- `shap.TreeExplainer` was applied to each fold's fitted `XGBClassifier` on that fold's preprocessed `X_test` (`45` encoded columns) and averaged across all 5 folds (verified max additivity error across folds: `3.42e-06`, ensemble base log-odds: `0.0458`).
- **These SHAP values explain the raw log-odds (margin) output of the underlying 5-fold XGBoost ensemble, NOT direct additive deltas in final isotonic-calibrated probability.**
- Because isotonic calibration is monotonically non-decreasing, positive SHAP values push raw margins upward (non-decreasing calibrated probability) and negative SHAP values push raw margins downward, though flat isotonic plateaus can map small margin differences to identical probabilities.

---

## 2. Categorical Feature Aggregation Methodology

1. Programmatically mapped all `45` `ColumnTransformer` output columns back to their `19` original columns (`build_encoded_to_original_mapping` via `OneHotEncoder.categories_`).
2. Because Shapley values satisfy exact local additivity ($\sum_{j=1}^{45} \phi_{i,j} + \phi_0 = f(x_i)$), each customer $i$'s net contribution for original categorical feature $F$ with encoded columns $E(F)$ was aggregated by summing:
   $$\phi_i^{(F)} = \sum_{e \in E(F)} \phi_{i,e}$$
3. Global importance for original features was then computed as $\text{mean}_i |\phi_i^{(F)}|$, preventing double-counting of zero-indicator dummy columns while preserving per-customer additive exactness (`agg_shap.sum(axis=1) == encoded_shap.sum(axis=1)`).

---

## 3. Global Feature Importance & Impact Direction

### Top 10 Original Features (Aggregated SHAP, Raw XGBoost Log-Odds)

| Rank | Original Feature | Mean \|SHAP\| | Std \|SHAP\| | Min SHAP | Max SHAP | Primary Direction Observed |
|---:|---|---:|---:|---:|---:|---|
| 1 | `Contract` | `0.8068` | `0.3429` | `-2.0133` | `+0.7965` | `Month-to-month` increases risk (`+`), `One/Two year` lowers risk (`-`) |
| 2 | `tenure` | `0.3226` | `0.1824` | `-0.9134` | `+0.6985` | Lower tenure increases risk (`corr = -0.8476`) |
| 3 | `MonthlyCharges` | `0.2437` | `0.1408` | `-0.5111` | `+0.7909` | Higher monthly charges increase risk (`corr = +0.8576`) |
| 4 | `InternetService` | `0.2142` | `0.0801` | `-0.4751` | `+0.3373` | `Fiber optic` increases risk (`corr = +0.9379`), `DSL`/`No` lowers risk |
| 5 | `OnlineSecurity` | `0.2123` | `0.0635` | `-0.4501` | `+0.3566` | `No` increases risk (`corr = +0.9766`) |
| 6 | `PaymentMethod` | `0.1467` | `0.0473` | `-0.2831` | `+0.3233` | `Electronic check` increases risk (`corr = +0.9672`) |
| 7 | `TechSupport` | `0.1455` | `0.0526` | `-0.3655` | `+0.1901` | `No` increases risk (`corr = +0.9671`) |
| 8 | `TotalCharges` | `0.1215` | `0.0866` | `-0.3393` | `+0.4223` | Lower cumulative charges correlate with higher risk (`corr = -0.5570`) |
| 9 | `PaperlessBilling` | `0.0927` | `0.0528` | `-0.3284` | `+0.1237` | `No` lowers risk (`corr = -0.9260`) |
| 10 | `MultipleLines` | `0.0692` | `0.0318` | `-0.2093` | `+0.1431` | `No` lowers risk (`corr = -0.9005`) |

---

## 4. Customer-Level Cohort & Individual Explanations (`t = 0.31`, Anonymized)

### Cohort Breakdown (`n = 1,409`)
- **High Risk (`p >= 0.60`):** `167` customers (`11.85%`), actual churn `74.85%` (`125/167`), mean predicted prob `0.7619`, median tenure `3.0` mo.
- **Moderate Risk (`0.31 <= p < 0.60`):** `375` customers (`26.61%`), actual churn `45.60%` (`171/375`), mean predicted prob `0.4497`, median tenure `13.0` mo.
- **Low Risk (`p < 0.31`):** `867` customers (`61.53%`), actual churn `9.00%` (`78/867`), mean predicted prob `0.0929`, median tenure `47.0` mo.
- **Outcomes at `t = 0.31`:** `TP = 296` (`21.01%`), `FP = 246` (`17.46%`), `TN = 789` (`56.00%`), `FN = 78` (`5.54%`).

### Representative Anonymized Customers
- **`CUST_1091` (High-Confidence TP, `p=1.0000`, actual=`1`):** `Month-to-month` (`+0.7057`), `tenure=1` (`+0.5121`), `Fiber optic` (`+0.2207`), `MonthlyCharges=95.10` (`+0.1868`), `TotalCharges=95.10` (`+0.1577`), `OnlineSecurity=No` (`+0.1540`), `TechSupport=No` (`+0.1370`).
- **`CUST_0686` (Moderate-Risk TP, `p=0.5992`, actual=`1`):** `Month-to-month` (`+0.6930`), `tenure=6` (`+0.3200`), `Fiber optic` (`+0.2778`), `OnlineSecurity=No` (`+0.1835`), partially offset by `Credit card (automatic)` (`-0.1868`) and `MultipleLines=No` (`-0.1227`).
- **`CUST_0890` (High-Risk FP, `p=0.9328`, actual=`0`):** Shares identical high-risk profile (`Month-to-month` `+0.7291`, `tenure=2` `+0.4132`, `OnlineSecurity=No` `+0.1998`, `Fiber optic` `+0.1929`, `Electronic check` `+0.1221`) yet remained retained in the snapshot—highlighting that high-risk structural profiles still contain non-churners (`~25%` of high-risk tier).
- **`CUST_0688` (Missed Churner FN, `p=0.0084`, actual=`1`):** `Two year` (`-1.5716`), `tenure=72` (`-0.6154`), `OnlineSecurity=Yes` (`-0.1960`), `TechSupport=Yes` (`-0.1593`). Missed because long-tenured, two-year contract customers rarely churn (`2.68%` in test), suggesting unobserved external churn triggers (e.g., relocation, competitor offers, contract expiration timing) absent from static billing features.
- **`CUST_0476` (Low-Risk TN, `p=0.0000`, actual=`0`):** `Two year` (`-1.3917`), `tenure=72` (`-0.5210`), `MonthlyCharges=24.25` (`-0.2925`), `No internet service` (`-0.2436` / `-0.1516` / `-0.1344`).
- **`CUST_0843` (Borderline Low-Risk TN, `p=0.3086`, actual=`0`):** Protective `One year` (`-0.6042`), `OnlineSecurity=Yes` (`-0.2913`), `tenure=56` (`-0.2234`) nearly balanced by `MonthlyCharges=100.55` (`+0.2962`), `Electronic check` (`+0.2314`), and `Fiber optic` (`+0.1424`).

---

## 5. Limitations & Potential Sources of Bias

- **TreeSHAP Independence vs. Correlated Features:** TreeSHAP (path-dependent) distributes credit across correlated features (`tenure`, `MonthlyCharges`, `TotalCharges`; `InternetService` and add-on columns `"No internet service"`), so individual feature magnitudes reflect model split structure rather than isolated causal effects.
- **Static Snapshot Timing:** Without contract expiration dates or billing-cycle timestamps, models cannot distinguish a two-year customer nearing contract renewal from one mid-term (contributing to long-tenure FNs).
- **Predictive Association vs. Causal Impact:** High SHAP contributions indicate variables the model uses to predict churn risk under the historical distribution; they do **not** establish that altering a feature value will causally change churn probability.

---

## 6. Visualizations (`reports/figures/`)

- [19_global_shap_importance.png](../reports/figures/19_global_shap_importance.png)
- [20_shap_beeswarm_summary.png](../reports/figures/20_shap_beeswarm_summary.png)
- [21_shap_dependence_plots.png](../reports/figures/21_shap_dependence_plots.png)
- [22_customer_level_explanations.png](../reports/figures/22_customer_level_explanations.png)
- [23_churn_risk_distribution.png](../reports/figures/23_churn_risk_distribution.png)
- [24_retention_segment_analysis.png](../reports/figures/24_retention_segment_analysis.png)

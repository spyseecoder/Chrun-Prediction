# Retention Intelligence & Segment Insights

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Basis:** Held-out test evaluation predictions (`n = 1,409`, decision threshold `t = 0.31`) paired with 5-fold XGBoost TreeSHAP explanations (`mean_feature_shap_log_odds`).<br>
**Source Data:** [retention_segment_analysis.csv](../reports/evaluation/explainability/retention_segment_analysis.csv)

> **Important Methodological Note:** This document strictly distinguishes **data correlation** (observed test-set churn proportions), **model explanation** (SHAP raw log-odds associations), and **causal evidence**. Because no randomized retention experiments or A/B intervention outcomes exist in this dataset, all proposed retention actions are **hypotheses for controlled testing** rather than proven churn-reduction levers.

---

## 1. High-Priority Churn Risk Segments (`n = 1,409` Test Set)

### Segment 1: Month-to-Month Contract + Fiber Optic Internet
- **Observed Pattern:** Customers combining flexible `Month-to-month` billing with `Fiber optic` service represent the largest concentration of flagged risk.
- **Supporting Counts & Rates:** `n = 421` customers (`29.88%` of test set); **`379`** predicted churn at `t = 0.31` (**`90.02%`** predicted churn rate); **`222`** actual churners (**`52.73%`** actual churn rate; `59.36%` of all `374` test churners).
- **Model Explanation:** Mean `Contract` SHAP = `+0.6191` log-odds; `InternetService=Fiber optic` and `MonthlyCharges` push raw margins strongly upward.
- **Potential Retention Action (Hypothesis):** Test targeted contract-upgrade incentives (e.g., 1-year loyalty discount or price-lock offer) paired with onboarding service quality checks in a controlled A/B campaign.
- **Limitations:** High churn may reflect price-sensitive customer self-selection into month-to-month plans or competitive fiber pricing rather than fiber service failure; uplift must be validated experimentally.

### Segment 2: Early-Tenure Month-to-Month Customers (`tenure <= 12` months)
- **Observed Pattern:** Newly onboarded customers without term commitments exhibit elevated early attrition.
- **Supporting Counts & Rates:** `n = 400` customers; **`320`** predicted churn (**`80.00%`**); **`210`** actual churners (**`52.50%`** actual churn rate). Overall `0–12 mo` tenure cohort (`n = 449`) shows `47.88%` actual churn vs. `13.13%` for `25–72 mo` (`n = 754`).
- **Model Explanation:** Mean `tenure` SHAP = `+0.3484` log-odds (`+0.3288` across all `0–12 mo` customers vs. `-0.3660` for `25–72 mo`).
- **Potential Retention Action (Hypothesis):** Pilot structured first-90-day onboarding check-ins, proactive bill-shock explanations, and early-tenure milestone benefits.
- **Limitations:** Early churners may include inherently transient customers who cannot be retained economically; outreach costs must be weighed against expected lifetime value.

### Segment 3: Fiber Optic Without Security or Tech Support Add-Ons
- **Observed Pattern:** `Fiber optic` subscribers lacking both `OnlineSecurity` and `TechSupport` churn at over half the cohort rate.
- **Supporting Counts & Rates:** `n = 354` customers; **`299`** predicted churn (**`84.46%`**); **`194`** actual churners (**`54.80%`** actual churn rate). Across all internet subscribers, `OnlineSecurity=No` (`n = 701`) has `41.08%` actual churn vs. `15.40%` for `OnlineSecurity=Yes` (`n = 396`); `TechSupport=No` (`n = 702`) has `41.17%` vs. `15.19%` for `TechSupport=Yes` (`n = 395`).
- **Model Explanation:** Mean `OnlineSecurity` SHAP = `+0.1673` in the composite segment (`-0.2426` when `OnlineSecurity=Yes`); `TechSupport=Yes` carries `-0.1837` log-odds.
- **Potential Retention Action (Hypothesis):** Test complimentary trial bundles of `OnlineSecurity` / `TechSupport` or proactive technical health checks for high-tier fiber customers.
- **Limitations:** Bundled add-on uptake is strongly confounded by tenure and customer engagement; merely gifting free security/support may not replicate the retention behavior of customers who organically opted in.

### Segment 4: Electronic Check Payers
- **Observed Pattern:** Customers paying via `Electronic check` show markedly higher churn than automatic bank/card payers.
- **Supporting Counts & Rates:** `n = 474` customers; **`320`** predicted churn (**`67.51%`**); **`206`** actual churners (**`43.46%`** actual churn rate) vs. **`17.73%`** (`108/609`) among automatic bank transfer / credit card payers.
- **Model Explanation:** Mean `PaymentMethod` SHAP = `+0.1772` for `Electronic check` vs. `-0.1213` for automatic payments.
- **Potential Retention Action (Hypothesis):** Test friction-reducing autopay enrollment incentives (e.g., small one-time bill credit for switching to automatic card/bank billing).
- **Limitations:** `Electronic check` usage may be a proxy for lower commitment or unbanked/budget-constrained demographics rather than payment-method friction causing churn.

### Segment 5: High Monthly Charges (Top Tercile `>= ~83.4` Monetary Units)
- **Observed Pattern:** Higher-paying subscribers show elevated risk concentration when combined with short contracts or lack of add-ons.
- **Supporting Counts & Rates:** `n = 471` customers; **`227`** predicted churn (**`48.20%`**); **`148`** actual churners (**`31.42%`** actual churn rate).
- **Model Explanation:** Mean `MonthlyCharges` SHAP = `+0.1858` log-odds (`value_shap_corr = +0.8576`).
- **Potential Retention Action (Hypothesis):** Prioritize high-ARPU at-risk accounts (`p >= 0.60`, `n = 167` test customers with median monthly charges `79.90` and `74.85%` actual churn) for higher-touch retention outreach or tier-rightsizing reviews.
- **Limitations:** Offering discounts to high-ARPU customers carries margin erosion risk (`246` false positives at `t = 0.31`), making uplift modeling or randomized holdout groups essential before broad rollout.

---

## 2. Operational Triage & Limitations Summary

- **Tiered Outreach Concept (Untested Hypothesis):** Using `t = 0.31` splits predicted churners into **High Risk (`p >= 0.60`, `n = 167`, `74.85%` actual churn)** for proactive human/high-value retention offers and **Moderate Risk (`0.31 <= p < 0.60`, `n = 375`, `45.60%` actual churn)** for low-cost automated nudges (autopay/contract/support prompts), while leaving **Low Risk (`p < 0.31`, `n = 867`, `9.00%` actual churn)** undisturbed.
- **Missed Long-Tenure Churners (`FN = 78`):** Customers on `One year` or `Two year` contracts with `33.0` median tenure account for the `78` missed churners (`5.54%` of test set), indicating that contract-renewal window signals and customer-service interaction logs should be prioritized in future data collection.

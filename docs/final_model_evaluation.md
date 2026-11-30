# Final Model Evaluation Report

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**Selected Model Artifact:** `models/selected_model.joblib` (`CalibratedClassifierCV` wrapping tuned `XGBClassifier`, `isotonic` calibration)<br>
**Model SHA-256:** `89eb05361fa18c5fa19663b26c5dca937719e9a6de4b32a9cfc407f99417860f`<br>
**Evaluation Notebook:** [notebooks/07_final_model_evaluation.ipynb](../notebooks/07_final_model_evaluation.ipynb)<br>
**Evaluation Scope:** Single-pass validation on the untouched 20% stratified test split (`1,409` customers: `374` churned, `1,035` retained). No retraining, hyperparameter tuning, recalibration, or threshold adjustments were performed.

---

## 1. Pre-Evaluation Verification

All 7 pre-evaluation checks passed prior to scoring `X_test`:
1. Model fitted exclusively on the 80% training split (`5,634` customers; `test_set_evaluated=False` confirmed in `models/selected_model_config.json`).
2. Test data was excluded from hyperparameter optimization (`RandomizedSearchCV`).
3. Test data was excluded from probability calibration (`CalibratedClassifierCV`).
4. Test data was excluded from threshold selection (`0.31`, `0.26`, `0.50` fixed from OOF predictions).
5. `customerID` excluded from `model.feature_names_in_`.
6. Input schema (`19` untransformed feature columns) matched `X_test.columns` identically.
7. `models/selected_model.joblib` loaded cleanly and its SHA-256 remained unchanged before and after evaluation.

---

## 2. Final Test Metrics & Threshold Comparison (`n = 1,409`)

Shared threshold-independent probability metrics:
- **ROC-AUC:** `0.8481` (95% stratified bootstrap CI: `[0.8264, 0.8674]`)
- **Average Precision (PR-AUC):** `0.6613` (95% stratified bootstrap CI: `[0.6176, 0.7039]`)
- **Brier Score:** `0.13500` (95% CI: `[0.12652, 0.14420]`)
- **Log Loss:** `0.41428` (95% CI: `[0.39091, 0.43961]`)
- **Expected Calibration Error (ECE, 10 bins):** `0.02804` (95% CI: `[0.02086, 0.05016]`)

| Threshold Role | Threshold | Accuracy | Precision | Recall | F1 | Specificity | Balanced Acc | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default Reference | `0.50` | `0.8006` | `0.6486` | `0.5428` | `0.5910` | `0.8937` | `0.7183` | `203` | `110` | `925` | `171` |
| **Primary (OOF Max F1)** | **`0.31`** | `0.7700` | `0.5461` | `0.7914` | **`0.6463`** | `0.7623` | **`0.7769`** | `296` | `246` | `789` | `78` |
| Secondary (OOF Balanced Acc) | `0.26` | `0.7523` | `0.5214` | `0.8128` | `0.6353` | `0.7304` | `0.7716` | `304` | `279` | `756` | `70` |

### Stratified Bootstrap 95% Confidence Intervals (`2,000` resamples, `random_state=42`)
- **`t = 0.50`:** Accuracy `[0.7807, 0.8190]`, Precision `[0.6042, 0.6939]`, Recall `[0.4893, 0.5909]`, F1 `[0.5474, 0.6306]`, Balanced Acc `[0.6907, 0.7437]`.
- **`t = 0.31`:** Accuracy `[0.7487, 0.7913]`, Precision `[0.5174, 0.5761]`, Recall `[0.7513, 0.8289]`, F1 `[0.6172, 0.6750]`, Balanced Acc `[0.7526, 0.8002]`.
- **`t = 0.26`:** Accuracy `[0.7296, 0.7736]`, Precision `[0.4943, 0.5486]`, Recall `[0.7727, 0.8503]`, F1 `[0.6072, 0.6625]`, Balanced Acc `[0.7476, 0.7943]`.

---

## 3. Calibration Performance (OOF vs. Held-Out Test)

| Evaluation Split | Brier Score | Log Loss | ECE (10 bins) | MCE (10 bins) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Nested OOF (`n = 5,634`) | `0.13298` | `0.41083` | `0.00900` | `0.06338` | `0.84947` | `0.66818` |
| Held-Out Test (`n = 1,409`) | `0.13500` | `0.41428` | `0.02804` | `0.08611` | `0.84805` | `0.66126` |

- **Interpretation & Limitations:** Proper scoring rules (`Brier Score` `+0.00202`, `Log Loss` `+0.00345`) generalize tightly from OOF to the unseen test set. `ECE` rises from `0.00900` to `0.02804` (`95% CI [0.02086, 0.05016]`), reflecting expected finite-sample bin variance at `n = 1,409` (smaller counts in upper probability bins) and the piecewise-constant nature of isotonic regression when evaluated on an unseen sample.

---

## 4. Generalization Analysis Across Stages

| Stage | Samples | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Balanced Acc | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 5-Fold CV (`t=0.50`) | `5,634` | `0.8246` | `0.6288` | `0.7843` | `0.6121` | `0.5151` | `0.5590` | `0.6983` | — |
| Optimized 5-Fold CV (`t=0.50`) | `5,634` | `0.8480` | `0.6699` | `0.7636` | `0.5379` | `0.7766` | `0.6354` | `0.7677` | — |
| Nested 5×5 CV Uncalibrated (`t=0.50`) | `5,634` | `0.8496` | `0.6712` | `0.7797` | `0.5758` | `0.7077` | `0.6271` | `0.7567` | `0.14660` |
| Nested OOF Calibrated (`isotonic`, `t=0.50`) | `5,634` | `0.8495` | `0.6682` | `0.8064` | `0.6669` | `0.5398` | `0.5967` | `0.7212` | `0.13298` |
| Nested OOF Calibrated (`isotonic`, `t=0.31`) | `5,634` | `0.8495` | `0.6682` | `0.7741` | `0.5543` | `0.7585` | `0.6405` | `0.7691` | `0.13298` |
| **Final Unseen Test (`isotonic`, `t=0.50`)** | `1,409` | `0.8481` | `0.6613` | `0.8006` | `0.6486` | `0.5428` | `0.5910` | `0.7183` | `0.13500` |
| **Final Unseen Test (`isotonic`, `t=0.31`)** | `1,409` | `0.8481` | `0.6613` | `0.7700` | `0.5461` | `0.7914` | `0.6463` | `0.7769` | `0.13500` |

- **No Overfitting Detected:** Held-out test ROC-AUC (`0.8481`) and PR-AUC (`0.6613`) sit within `-0.0014` and `-0.0069` of Nested OOF (`0.8495` / `0.6682`), well inside their 95% bootstrap confidence intervals (`[0.8264, 0.8674]` and `[0.6176, 0.7039]`). Slight differences between OOF and test F1 (`0.6405` vs `0.6463` at `t=0.31`) are within sampling variability and should not be over-interpreted as statistically significant improvements.

---

## 5. Business Interpretation (Unseen Test Set, `374` Actual Churners / `1,035` Retained)

- **Default Threshold (`0.50`):** Identifies **`203`** churners (`54.28%` recall), misses **`171`** churners (`45.72%` FNR), and incorrectly flags **`110`** retained customers (`10.63%` FPR; `313` total outreach flags).
- **Primary Threshold (`0.31`):** Identifies **`296`** churners (`79.14%` recall), misses **`78`** churners (`20.86%` FNR), and incorrectly flags **`246`** retained customers (`23.77%` FPR; `542` total outreach flags).
  - *Trade-off vs. `0.50`:* Captures **`93` additional churners** at the cost of **`136` additional false alarms** (`229` extra outreach contacts total).
- **Secondary Threshold (`0.26`):** Identifies **`304`** churners (`81.28%` recall), misses **`70`** churners (`18.72%` FNR), and incorrectly flags **`279`** retained customers (`26.96%` FPR; `583` total outreach flags).
  - *Trade-off vs. `0.31`:* Captures **`8` additional churners** while adding **`33` false alarms** (`41` extra contacts), illustrating diminishing recall returns below `0.31`.
- **Operational Implication:** Choosing between `0.50`, `0.31`, and `0.26` depends on outreach capacity and validated customer lifetime value vs. retention offer cost, which are intentionally not assumed here.

---

## 6. Generated Visualizations (`reports/figures/`)

- [15_final_test_roc_pr_curves.png](../reports/figures/15_final_test_roc_pr_curves.png)
- [16_final_test_confusion_matrices.png](../reports/figures/16_final_test_confusion_matrices.png)
- [17_final_test_calibration_curve.png](../reports/figures/17_final_test_calibration_curve.png)
- [18_generalization_across_stages.png](../reports/figures/18_generalization_across_stages.png)

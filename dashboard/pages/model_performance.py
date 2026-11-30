"""Model Performance page displaying verified CV, Nested CV, OOF, and Holdout Test evaluation artifacts."""

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_calibration_curve_chart,
    build_generalization_stage_chart,
    build_methodology_model_comparison_chart,
    build_multi_threshold_confusion_chart,
    build_threshold_tradeoff_chart,
)
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.insights_loader import ModelPerformanceArtifacts

_METRIC_EXPLANATIONS: list[dict[str, str]] = [
    {
        "Metric": "ROC-AUC",
        "Meaning in Churn Context": "Probability that a randomly chosen actual churner receives a higher predicted churn score than a retained customer across all thresholds.",
    },
    {
        "Metric": "Average Precision (PR-AUC)",
        "Meaning in Churn Context": "Precision averaged across recall levels; emphasizes positive-class (churner) ranking quality under class imbalance (26.54% churn prevalence).",
    },
    {
        "Metric": "Recall (Sensitivity)",
        "Meaning in Churn Context": "Share of actual churners flagged by the model (TP / (TP + FN)). High recall reduces missed churners.",
    },
    {
        "Metric": "Precision",
        "Meaning in Churn Context": "Share of flagged customers who actually churned (TP / (TP + FP)). High precision avoids wasted retention outreach.",
    },
    {
        "Metric": "F1-Score",
        "Meaning in Churn Context": "Harmonic mean of Precision and Recall balancing missed churners against false alarms; primary threshold 0.31 maximizes OOF F1.",
    },
    {
        "Metric": "Specificity",
        "Meaning in Churn Context": "Share of retained customers correctly left unflagged (TN / (TN + FP)), limiting unnecessary outreach to non-churners.",
    },
    {
        "Metric": "Balanced Accuracy",
        "Meaning in Churn Context": "Arithmetic mean of Recall and Specificity ((Recall + Specificity) / 2), weighting churn and retention classes equally.",
    },
    {
        "Metric": "Accuracy",
        "Meaning in Churn Context": "Overall fraction of correct predictions; can appear inflated under class imbalance and should not be used alone for model selection.",
    },
]


def _format_mean_std_table(df: pd.DataFrame, metrics: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build readable mean +- std summary columns from CV summary DataFrame."""
    rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        item: dict[str, str] = {"Model": str(r["model_name"])}
        for label, mean_col, std_col in metrics:
            if mean_col in df.columns:
                mean_val = float(r[mean_col])
                if std_col in df.columns:
                    std_val = float(r[std_col])
                    item[label] = f"{mean_val:.4f} ± {std_val:.4f}"
                else:
                    item[label] = f"{mean_val:.4f}"
        rows.append(item)
    return pd.DataFrame(rows)


def render_model_performance(artifacts: ModelPerformanceArtifacts | None) -> None:
    """Render static historical Model Performance evaluation views without API or model calls."""
    st.markdown(
        """
        <div class="dash-header">
            <h1 class="dash-title">Model Performance & Validation Evidence</h1>
            <p class="dash-subtitle">
                Static read-only view of Baseline CV, Hyperparameter-Optimized CV, Nested 5×5 CV, Isotonic OOF Calibration, and Final Unseen Holdout Test metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if artifacts is None:
        st.warning(
            "Required final evaluation artifacts could not be located under `reports/evaluation/final_test_results/`. "
            "Verify evaluation JSON/CSV outputs exist on disk."
        )
        return

    if artifacts.missing_optional_files:
        st.warning(
            "Some supplementary evaluation CSV files were unavailable: "
            + ", ".join(f"`{name}`" for name in artifacts.missing_optional_files)
        )

    st.markdown(
        render_status_pill(
            f"Frozen Artifact: {artifacts.selected_model.upper()} ({artifacts.calibration_method} calibration) | Holdout n = {artifacts.test_set_size:,}",
            "info",
        ),
        unsafe_allow_html=True,
    )

    # A. Final Holdout Test Overview
    st.markdown(
        f'<div class="section-heading">A. Final Holdout Test Overview (n = {artifacts.test_set_size:,}, Unseen 20% Split)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Evaluated once on untouched holdout data ({artifacts.test_positive_count} churned / {artifacts.test_negative_count} retained). "
        "No retraining, tuning, calibration, or threshold selection used this split."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Holdout ROC-AUC", f"{artifacts.roc_auc:.4f}", "Threshold-independent", "#1E3A8A")
    with k2:
        render_kpi_card("Holdout Average Precision", f"{artifacts.pr_auc:.4f}", "PR-AUC (26.54% base rate)", "#0284C7")
    with k3:
        render_kpi_card(f"Holdout F1 @ {artifacts.primary_threshold:.2f}", f"{artifacts.f1_at_primary:.4f}", "Primary threshold (OOF max F1)", "#16A34A")
    with k4:
        render_kpi_card(f"Holdout Recall @ {artifacts.primary_threshold:.2f}", f"{artifacts.recall_at_primary:.4f}", "296 / 374 churners detected", "#D97706")

    k5, k6, k7, k8 = st.columns(4)
    with k5:
        render_kpi_card(f"Holdout Balanced Acc @ {artifacts.primary_threshold:.2f}", f"{artifacts.balanced_accuracy_at_primary:.4f}", "Equal class weight", "#1E3A8A")
    with k6:
        render_kpi_card("Holdout Brier Score", f"{artifacts.brier_score:.4f}", "Probability accuracy", "#475569")
    with k7:
        render_kpi_card("Holdout Log Loss", f"{artifacts.log_loss:.5f}", "Cross-entropy loss", "#475569")
    with k8:
        render_kpi_card("Holdout ECE (10 bins)", f"{artifacts.ece:.5f}", f"MCE: {artifacts.mce:.5f}", "#475569")

    # B. Model Comparison by Evaluation Methodology
    st.markdown('<div class="section-heading">B. Model Comparison Across Distinct Evaluation Methodologies</div>', unsafe_allow_html=True)
    st.info(
        "**Methodological Separation Guardrail:** Baseline CV, Optimized CV, Nested 5×5 CV, Nested OOF Calibration (`n = 5,634`), "
        "and Final Holdout Test (`n = 1,409`) measure distinct validation stages and protocols. Inspect each tab separately rather than "
        "mixing scores across methodologies."
    )

    tab_base, tab_opt, tab_nested, tab_oof, tab_holdout = st.tabs(
        [
            "1. Baseline 5-Fold CV",
            "2. Optimized 5-Fold CV",
            "3. Nested 5×5 CV",
            "4. OOF Calibration",
            "5. Final Holdout Test",
        ]
    )

    with tab_base:
        if artifacts.baseline_cv_df is not None:
            st.caption("Untuned baseline models evaluated with 5-Fold Stratified CV on the 80% training set (`n = 5,634`, threshold `0.50`). Mean ± SD reported.")
            st.plotly_chart(
                build_methodology_model_comparison_chart(
                    artifacts.baseline_cv_df,
                    title="Baseline 5-Fold CV Model Comparison (Mean ± 1 SD, n = 5,634)",
                    roc_col="roc_auc_mean",
                    pr_col="pr_auc_mean",
                    roc_std_col="roc_auc_std",
                    pr_std_col="pr_auc_std",
                ),
                width="stretch",
            )
            st.dataframe(
                _format_mean_std_table(
                    artifacts.baseline_cv_df,
                    [
                        ("PR-AUC", "pr_auc_mean", "pr_auc_std"),
                        ("ROC-AUC", "roc_auc_mean", "roc_auc_std"),
                        ("F1 (t=0.50)", "f1_mean", "f1_std"),
                        ("Recall", "recall_mean", "recall_std"),
                        ("Precision", "precision_mean", "precision_std"),
                        ("Balanced Acc", "balanced_accuracy_mean", "balanced_accuracy_std"),
                    ],
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("`baseline_cv_summary.csv` is not available.")

    with tab_opt:
        if artifacts.optimized_cv_df is not None:
            st.caption("Hyperparameter-optimized models via `RandomizedSearchCV` (`scoring=average_precision`, 5-Fold Stratified CV on `n = 5,634`, mean ± SD).")
            st.plotly_chart(
                build_methodology_model_comparison_chart(
                    artifacts.optimized_cv_df,
                    title="Optimized 5-Fold CV Model Comparison (Mean ± 1 SD, n = 5,634)",
                    roc_col="roc_auc_mean",
                    pr_col="pr_auc_mean",
                    roc_std_col="roc_auc_std",
                    pr_std_col="pr_auc_std",
                ),
                width="stretch",
            )
            st.dataframe(
                _format_mean_std_table(
                    artifacts.optimized_cv_df,
                    [
                        ("PR-AUC", "pr_auc_mean", "pr_auc_std"),
                        ("ROC-AUC", "roc_auc_mean", "roc_auc_std"),
                        ("F1", "f1_mean", "f1_std"),
                        ("Recall", "recall_mean", "recall_std"),
                        ("Precision", "precision_mean", "precision_std"),
                        ("Balanced Acc", "balanced_accuracy_mean", "balanced_accuracy_std"),
                    ],
                ),
                hide_index=True,
                width="stretch",
            )
            if artifacts.baseline_vs_optimized_df is not None:
                st.markdown("**Baseline vs. Optimized Deltas (Within 5-Fold Training CV)**")
                cols = ["model_name", "baseline_pr_auc", "optimized_pr_auc", "delta_pr_auc", "baseline_roc_auc", "optimized_roc_auc", "delta_roc_auc"]
                avail = [c for c in cols if c in artifacts.baseline_vs_optimized_df.columns]
                st.dataframe(artifacts.baseline_vs_optimized_df[avail], hide_index=True, width="stretch")
        else:
            st.info("`optimized_cv_summary.csv` is not available.")

    with tab_nested:
        if artifacts.nested_cv_df is not None:
            st.caption("Unbiased model family comparison using Nested 5×5 Stratified CV (`n = 5,634` outer OOF folds, mean ± SD).")
            st.plotly_chart(
                build_methodology_model_comparison_chart(
                    artifacts.nested_cv_df,
                    title="Nested 5×5 Stratified CV Comparison (Mean ± 1 SD, n = 5,634)",
                    roc_col="roc_auc_mean",
                    pr_col="pr_auc_mean",
                    roc_std_col="roc_auc_std",
                    pr_std_col="pr_auc_std",
                ),
                width="stretch",
            )
            st.dataframe(
                _format_mean_std_table(
                    artifacts.nested_cv_df,
                    [
                        ("PR-AUC", "pr_auc_mean", "pr_auc_std"),
                        ("ROC-AUC", "roc_auc_mean", "roc_auc_std"),
                        ("Brier Score", "brier_score_mean", "brier_score_std"),
                        ("F1", "f1_mean", "f1_std"),
                        ("Recall", "recall_mean", "recall_std"),
                        ("Balanced Acc", "balanced_accuracy_mean", "balanced_accuracy_std"),
                    ],
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("`nested_cv_summary.csv` is not available.")

    with tab_oof:
        if artifacts.oof_calibration_df is not None:
            st.caption("Nested Out-of-Fold (`n = 5,634`) comparison across uncalibrated, sigmoid, and isotonic calibration candidates.")
            st.dataframe(artifacts.oof_calibration_df, hide_index=True, width="stretch")
        else:
            st.info("`calibration_comparison.csv` is not available.")

    with tab_holdout:
        st.caption(
            f"Final single-pass unseen holdout test evaluation (`n = {artifacts.test_set_size:,}`) "
            f"for frozen `{artifacts.selected_model}` (`{artifacts.calibration_method}` calibration)."
        )
        st.dataframe(artifacts.metrics_by_threshold_df, hide_index=True, width="stretch")

    # C. Classification Metrics Explanation
    st.markdown('<div class="section-heading">C. Classification Metrics in Customer Churn Context</div>', unsafe_allow_html=True)
    with st.expander("Metric Definitions & Operational Interpretation", expanded=False):
        st.dataframe(pd.DataFrame(_METRIC_EXPLANATIONS), hide_index=True, width="stretch")

    # D. Threshold Comparison
    st.markdown('<div class="section-heading">D. Pre-Selected Threshold Comparison (Final Holdout Test)</div>', unsafe_allow_html=True)
    st.caption("Read-only evaluation across the three fixed operating thresholds (`0.50`, `0.31`, `0.26`) selected prior to test scoring.")
    display_thresh_cols = ["threshold", "precision", "recall", "f1", "balanced_accuracy", "specificity", "accuracy", "tp", "fp", "tn", "fn"]
    avail_thresh_cols = [c for c in display_thresh_cols if c in artifacts.metrics_by_threshold_df.columns]
    st.dataframe(artifacts.metrics_by_threshold_df[avail_thresh_cols], hide_index=True, width="stretch")
    st.plotly_chart(build_threshold_tradeoff_chart(artifacts.metrics_by_threshold_df), width="stretch")

    if artifacts.confidence_intervals_df is not None:
        with st.expander("95% Stratified Bootstrap Confidence Intervals (2,000 Resamples, Final Test Set)", expanded=False):
            st.dataframe(artifacts.confidence_intervals_df, hide_index=True, width="stretch")

    # E. Confusion Matrices
    st.markdown('<div class="section-heading">E. Final Holdout Confusion Matrices (`0.50`, `0.31`, `0.26`)</div>', unsafe_allow_html=True)
    st.plotly_chart(build_multi_threshold_confusion_chart(artifacts.confusion_matrices_df), width="stretch")
    st.markdown(
        "- **True Positives (TP):** Actual churners flagged by the model (highest recovery value; `296` at `0.31` vs `203` at `0.50`).\n"
        "- **False Positives (FP):** Retained customers mistakenly flagged for retention outreach (unnecessary outreach cost; `246` at `0.31` vs `110` at `0.50`).\n"
        "- **True Negatives (TN):** Retained customers left undisturbed (`789` at `0.31`).\n"
        "- **False Negatives (FN):** Actual churners missed by the model (`78` at `0.31` vs `171` at `0.50`; reducing misses at `0.26` gains `8` TPs at `33` extra FPs)."
    )

    # F. Calibration Analysis
    st.markdown('<div class="section-heading">F. Probability Calibration (OOF vs. Final Holdout Test)</div>', unsafe_allow_html=True)
    if artifacts.test_calibration_df is not None:
        st.dataframe(artifacts.test_calibration_df, hide_index=True, width="stretch")

    cal_col1, cal_col2 = st.columns([1.35, 1.0])
    with cal_col1:
        if artifacts.calibration_bins:
            st.plotly_chart(build_calibration_curve_chart(artifacts.calibration_bins), width="stretch")
        else:
            st.info("Bin-level reliability curve data is not available in `final_evaluation_summary.json`.")
    with cal_col2:
        st.markdown("**Why Calibration Matters for Churn Scoring**")
        st.write(
            "Well-calibrated probabilities allow predicted scores (e.g., `0.31` or `0.60`) to reflect empirical churn frequencies "
            "when setting risk-tier thresholds or estimating expected outreach yield."
        )
        st.warning(
            "**Calibration Limitations:** Isotonic calibration is **not perfect**. From Nested OOF (`n = 5,634`) to Final Test (`n = 1,409`), "
            "Brier Score shifts tightly (`0.13298` → `0.13500`), while Expected Calibration Error increases (`0.00900` → `0.02804`, "
            "`MCE = 0.08611`) due to smaller sample counts in upper bins and piecewise-constant isotonic plateaus."
        )
        if artifacts.calibration_bins:
            bin_df = pd.DataFrame(artifacts.calibration_bins)[["bin", "bin_low", "bin_high", "count", "mean_predicted_prob", "fraction_positives"]]
            st.dataframe(bin_df, hide_index=True, width="stretch")

    # G. Model Generalization
    st.markdown('<div class="section-heading">G. Model Generalization & Single-Holdout Limitations</div>', unsafe_allow_html=True)
    if artifacts.generalization_df is not None:
        st.dataframe(artifacts.generalization_df, hide_index=True, width="stretch")
        st.plotly_chart(build_generalization_stage_chart(artifacts.generalization_df), width="stretch")

    st.info(
        "**Generalization Assessment:** Held-out test ROC-AUC (`0.8481`) and PR-AUC (`0.6613`) align closely with Nested OOF "
        "(`0.8495` / `0.6682`), remaining well within 95% bootstrap confidence intervals (`[0.8264, 0.8674]` and `[0.6176, 0.7039]`), "
        "showing no signs of overfitting. **Limitations:** Because this is a single static 20% holdout split (`n = 1,409`), "
        "it cannot measure temporal distribution shift, seasonal pricing changes, or post-intervention behavior drift."
    )

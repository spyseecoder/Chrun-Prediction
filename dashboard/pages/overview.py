"""Overview page: live API/model status, final holdout KPIs, distribution, and thresholds."""

import html
import pandas as pd
import streamlit as st

from dashboard.api_client import ApiResult
from dashboard.components.charts import (
    build_churn_distribution_chart,
    build_confusion_matrix_chart,
    build_performance_summary_chart,
)
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.config import DashboardConfig, OverviewArtifacts


def render_overview(
    cfg: DashboardConfig,
    health_res: ApiResult,
    model_info_res: ApiResult,
    artifacts: OverviewArtifacts | None,
) -> None:
    """Render the complete Overview page with clear live vs. static artifact separation."""
    # A. Header
    if health_res.ok and health_res.data and health_res.data.get("model_loaded"):
        conn_badge = render_status_pill("Live API Connected", "ok")
    elif health_res.error_code == "MODEL_UNAVAILABLE":
        conn_badge = render_status_pill("Live API Degraded (Model Not Loaded)", "warn")
    else:
        conn_badge = render_status_pill("Live API Unavailable", "err")

    st.markdown(
        f"""
        <div class="dash-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <h1 class="dash-title">{html.escape(cfg.title)}</h1>
                {conn_badge}
            </div>
            <p class="dash-subtitle">
                Production analytics and churn scoring interface backed by FastAPI and a frozen isotonic-calibrated XGBoost model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not health_res.ok:
        st.warning(
            f"Live FastAPI service could not be reached or is degraded ({health_res.error_code}: "
            f"{health_res.error_message}). Live model status is unavailable; static holdout evaluation "
            "artifacts are shown separately below where available."
        )

    # B. Live Model & API Status
    st.markdown('<div class="section-heading">Live API & Model Status (FastAPI)</div>', unsafe_allow_html=True)
    if health_res.ok and health_res.data and model_info_res.ok and model_info_res.data:
        h = health_res.data
        m = model_info_res.data
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("API Status", str(h.get("api_status", "unknown")).upper(), f"Service: {h.get('service_status')}", "#16A34A")
        with c2:
            render_kpi_card("Model Loaded", "Yes" if h.get("model_loaded") else "No", f"Artifact: {m.get('artifact_id', 'n/a')}", "#16A34A")
        with c3:
            render_kpi_card("Model Type", str(m.get("model_type", "n/a")), f"Base: {m.get('model_name', 'n/a')}", "#1D4ED8")
        c4, c5, c6 = st.columns(3)
        with c4:
            render_kpi_card("Calibration", str(m.get("calibration_method", "n/a")).capitalize(), "Leakage-safe CV calibration", "#1D4ED8")
        with c5:
            render_kpi_card("Feature Count", str(m.get("expected_feature_count", "n/a")), "Untransformed model inputs", "#1D4ED8")
        with c6:
            render_kpi_card("Primary Threshold", f"{float(m.get('primary_threshold', cfg.primary_threshold)):.2f}", "OOF F1-optimal operating point", "#D97706")
    else:
        st.info(
            "Live API status and model metadata are currently unavailable. Start FastAPI with "
            "`source venv/bin/activate && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` "
            "and click **Refresh API Status** in the top navigation bar."
        )

    # C. Performance KPIs (Static Final Holdout Test Artifacts)
    st.markdown(
        '<div class="section-heading">Final Holdout Test Evaluation KPIs (Static Artifacts, n = 1,409)</div>',
        unsafe_allow_html=True,
    )
    if artifacts is None:
        st.error(
            "Final holdout evaluation summary artifact (`final_evaluation_summary.json`) was not found. "
            "Static performance metrics and charts cannot be displayed."
        )
        return

    st.caption(
        "Source: frozen holdout test evaluation (`20%` stratified split, `n = 1,409`, never used during training, tuning, calibration, or threshold selection)."
    )
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("ROC-AUC", f"{artifacts.roc_auc:.4f}", "Holdout test discrimination", "#1E3A8A")
    with k2:
        render_kpi_card("Average Precision", f"{artifacts.pr_auc:.4f}", "Holdout PR-AUC", "#1E3A8A")
    with k3:
        render_kpi_card(f"F1 @ {artifacts.primary_threshold:.2f}", f"{artifacts.f1_at_primary:.4f}", "Primary threshold F1", "#2563EB")
    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card(f"Recall @ {artifacts.primary_threshold:.2f}", f"{artifacts.recall_at_primary:.4f}", "Churner capture rate", "#D97706")
    with k5:
        render_kpi_card(f"Balanced Acc @ {artifacts.primary_threshold:.2f}", f"{artifacts.balanced_accuracy_at_primary:.4f}", "Mean recall & specificity", "#2563EB")
    with k6:
        render_kpi_card("Brier Score", f"{artifacts.brier_score:.4f}", "Isotonic calibration error", "#0284C7")

    # D. Churn Distribution & E. Threshold Summary
    st.markdown(
        '<div class="section-heading">Holdout Test Population & Operating Thresholds</div>',
        unsafe_allow_html=True,
    )
    col_dist, col_thresh = st.columns([1, 1.35])

    with col_dist:
        st.markdown("**Holdout Test Population (`n = 1,409`, 20% Test Split)**")
        d1, d2, d3 = st.columns(3)
        with d1:
            render_kpi_card("Churned", f"{artifacts.churned_count:,}", "Actual Churn = Yes", "#D97706")
        with d2:
            render_kpi_card("Retained", f"{artifacts.retained_count:,}", "Actual Churn = No", "#1E3A8A")
        with d3:
            render_kpi_card("Churn Rate", f"{artifacts.churn_percentage:.2f}%", f"Retained: {artifacts.retained_percentage:.2f}%", "#475569")

        st.caption(
            "Counts reflect strictly the 1,409 holdout test customers (`374` churned, `1,035` retained), "
            "not the full 7,043-row dataset."
        )

    with col_thresh:
        st.markdown("**Approved Classification Thresholds (Precision–Recall Trade-Off)**")
        role_map = {
            0.31: "Primary (OOF Max F1)",
            0.50: "Default Reference",
            0.26: "Secondary (OOF Balanced Acc)",
        }
        rows = []
        for r in artifacts.metrics_by_threshold:
            t_val = float(r["threshold"])
            rows.append(
                {
                    "Threshold": f"{t_val:.2f}",
                    "Role": role_map.get(round(t_val, 2), "Approved"),
                    "Precision": f"{float(r['precision']):.4f}",
                    "Recall": f"{float(r['recall']):.4f}",
                    "F1": f"{float(r['f1']):.4f}",
                    "Balanced Acc": f"{float(r['balanced_accuracy']):.4f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Lowering the threshold from `0.50` to `0.31` or `0.26` increases churn recall (fewer missed churners) "
            "while trading off precision (more retained customers flagged for outreach)."
        )

    # F. Visualizations
    st.markdown('<div class="section-heading">Holdout Test Visualizations</div>', unsafe_allow_html=True)
    v1, v2, v3 = st.columns(3)
    with v1:
        st.plotly_chart(build_churn_distribution_chart(artifacts), width="stretch")
    with v2:
        st.plotly_chart(build_performance_summary_chart(artifacts), width="stretch")
    with v3:
        st.plotly_chart(build_confusion_matrix_chart(artifacts), width="stretch")

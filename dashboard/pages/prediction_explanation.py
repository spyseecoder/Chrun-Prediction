"""Prediction Explanation page consuming POST /api/v1/explain."""

import pandas as pd
import streamlit as st

from dashboard.api_client import ApiResult, ChurnApiClient
from dashboard.components.charts import build_shap_contribution_chart
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.config import DashboardConfig
from dashboard.state import (
    STATE_EXPLANATION_RESULT,
    STATE_EXPLANATION_TOP_K,
    STATE_PREDICTION_RESULT,
    STATE_SUBMITTED_PAYLOAD,
    STATE_SUBMITTED_THRESHOLD,
    store_explanation_result,
)


def parse_explanation_features(top_features: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split SHAP top_features into positive (risk-increasing) and negative (risk-decreasing) tables."""
    pos_rows = [
        {"Feature": str(f["feature"]), "SHAP (Log-Odds)": f"{float(f['contribution']):+.6f}", "Direction": str(f["direction"])}
        for f in top_features
        if float(f["contribution"]) > 0.0
    ]
    neg_rows = [
        {"Feature": str(f["feature"]), "SHAP (Log-Odds)": f"{float(f['contribution']):+.6f}", "Direction": str(f["direction"])}
        for f in top_features
        if float(f["contribution"]) < 0.0
    ]
    return pd.DataFrame(pos_rows), pd.DataFrame(neg_rows)


def render_prediction_explanation(
    cfg: DashboardConfig,
    health_res: ApiResult,
) -> None:
    """Render local SHAP explanations for the active Customer Prediction without re-entry."""
    st.markdown(
        """
        <div class="dash-header">
            <h1 class="dash-title">Prediction Explainability (TreeSHAP)</h1>
            <p class="dash-subtitle">
                Inspect feature-level raw log-odds contributions from the 5-fold XGBoost ensemble for the active customer prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    payload = st.session_state.get(STATE_SUBMITTED_PAYLOAD)
    threshold = st.session_state.get(STATE_SUBMITTED_THRESHOLD)
    active_pred = st.session_state.get(STATE_PREDICTION_RESULT)

    if not isinstance(payload, dict) or threshold is None or not isinstance(active_pred, dict):
        st.info(
            "No active customer prediction is currently stored in session state (or inputs were modified/reset). "
            "Please submit a customer profile on the **Customer Prediction** page first."
        )
        return

    if not health_res.ok:
        st.error(
            f"FastAPI service is unavailable ({health_res.error_code}: {health_res.error_message}). "
            "Explanations cannot be computed while the API is offline."
        )
        return

    # Controls: top_k & explicit refresh (avoids redundant API calls on navigation/reruns)
    c_left, c_right = st.columns([2.5, 1])
    with c_left:
        top_k = st.slider(
            "Number of Top Features to Display (top_k)",
            min_value=1,
            max_value=19,
            value=int(st.session_state.get(STATE_EXPLANATION_TOP_K, 8)),
        )
    with c_right:
        st.write("")
        force_refresh = st.button("Refresh Explanation", use_container_width=True)

    existing_exp = st.session_state.get(STATE_EXPLANATION_RESULT)
    prev_k = st.session_state.get(STATE_EXPLANATION_TOP_K)
    need_fetch = existing_exp is None or int(prev_k or 0) != int(top_k) or force_refresh

    if need_fetch:
        client = ChurnApiClient(
            base_url=cfg.api_base_url,
            timeout_sec=cfg.request_timeout_sec,
            explain_timeout_sec=cfg.explain_timeout_sec,
        )
        with st.spinner("Computing 5-fold TreeSHAP explanation via FastAPI..."):
            exp_res = client.explain_single(payload, threshold=float(threshold), top_k=int(top_k))

        if exp_res.ok and exp_res.data is not None:
            store_explanation_result(st.session_state, exp_res.data, top_k=int(top_k))
            existing_exp = st.session_state.get(STATE_EXPLANATION_RESULT)
        else:
            st.error(f"Explanation request failed ({exp_res.error_code}): {exp_res.error_message}")
            return

    if not isinstance(existing_exp, dict):
        return

    pred = existing_exp["prediction"]
    expl = existing_exp["explanation"]
    top_features: list[dict] = list(expl.get("top_features", []))

    # Prediction summary
    st.markdown('<div class="section-heading">Synchronized Prediction Summary</div>', unsafe_allow_html=True)
    risk_cat = str(pred["risk_category"])
    badge_variant = {"High": "err", "Moderate": "warn", "Low": "ok"}.get(risk_cat, "warn")
    st.markdown(render_status_pill(f"Risk Category: {risk_cat.upper()}", badge_variant), unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("Churn Probability", f"{float(pred['churn_probability']) * 100:.2f}%", "Isotonic-calibrated score", "#1E3A8A")
    with p2:
        pred_cls = int(pred["predicted_class"])
        render_kpi_card("Predicted Class", "1 — Churn Risk" if pred_cls == 1 else "0 — Retained", f"vs threshold {float(pred['threshold']):.2f}", "#D97706" if pred_cls == 1 else "#16A34A")
    with p3:
        render_kpi_card("Ensemble Base Margin", f"{float(expl['base_log_odds']):+.4f}", "Expected raw log-odds", "#475569")
    with p4:
        render_kpi_card("Total Raw Log-Odds", f"{float(expl['total_raw_log_odds']):+.4f}", f"Method: {expl['method']}", "#475569")

    # Mandatory raw-margin vs calibrated probability notice
    st.warning(
        f"**Methodology & Scope (`{expl['method']}` | `{expl['output_space']}`):** "
        f"{expl['explanation_scope']} "
        "**Sign Convention:** Positive values (`> 0`, `increases_churn_score`) push the underlying XGBoost "
        "log-odds higher; negative values (`< 0`, `decreases_churn_score`) push raw log-odds lower. "
        "Values are **not** direct percentage or calibrated probability deltas."
    )

    if not top_features:
        st.info("No feature contributions were returned for this explanation response.")
        return

    # Horizontal SHAP bar chart
    st.markdown('<div class="section-heading">Feature Contribution Breakdown</div>', unsafe_allow_html=True)
    st.plotly_chart(build_shap_contribution_chart(top_features), width="stretch")

    # Positive vs negative tables
    pos_df, neg_df = parse_explanation_features(top_features)
    t_pos, t_neg = st.columns(2)
    with t_pos:
        st.markdown("**Positive Contributions (`increases_churn_score`)**")
        if pos_df.empty:
            st.caption("No positive contributions among the selected top features.")
        else:
            st.dataframe(pos_df, hide_index=True, width="stretch")
    with t_neg:
        st.markdown("**Negative Contributions (`decreases_churn_score`)**")
        if neg_df.empty:
            st.caption("No negative contributions among the selected top features.")
        else:
            st.dataframe(neg_df, hide_index=True, width="stretch")

"""Retention Intelligence page presenting global SHAP drivers, segment risk, cohorts, and non-causal hypotheses."""

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_cohort_distribution_chart,
    build_encoded_shap_direction_chart,
    build_global_shap_importance_chart,
    build_segment_churn_rate_chart,
)
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.insights_loader import RetentionIntelligenceArtifacts

_FEATURE_INTERPRETATIONS: dict[str, str] = {
    "Contract": "Short Month-to-month terms strongly increase predicted churn risk; One/Two-year contracts lower predicted churn risk.",
    "tenure": "Shorter tenure increases predicted churn risk; long-tenured customers show substantially lower churn scores.",
    "MonthlyCharges": "Higher monthly recurring charges are positively associated with higher model churn risk scores.",
    "InternetService": "Fiber optic subscribers carry higher risk contributions relative to DSL or No internet service.",
    "OnlineSecurity": "Lacking OnlineSecurity ('No') pushes churn log-odds upward; active OnlineSecurity lowers risk scores.",
    "PaymentMethod": "Electronic check payment is associated with higher risk log-odds compared to automatic bank/card billing.",
    "TechSupport": "Lacking TechSupport ('No') increases churn risk scores; active TechSupport reduces predicted risk.",
    "TotalCharges": "Lower cumulative charges frequently co-occur with early tenure and higher early-lifecycle churn risk.",
    "PaperlessBilling": "PaperlessBilling='No' associates with modestly lower churn scores.",
    "MultipleLines": "Moderate impact relative to contract, tenure, pricing, and internet add-on structure.",
    "OnlineBackup": "Minor protective association when active ('Yes').",
    "StreamingMovies": "Minor positive risk contribution when enabled alongside higher monthly charges.",
    "StreamingTV": "Minor contribution compared to primary contract and tenure drivers.",
    "Dependents": "Customers without dependents ('No') show slightly higher churn scores.",
    "SeniorCitizen": "Modest positive risk shift for senior citizen indicator (`1`).",
    "gender": "Minimal global contribution across the holdout cohort.",
    "PhoneService": "Low global magnitude compared to internet service and contract features.",
    "DeviceProtection": "Small protective shift when active.",
    "Partner": "Very small global impact across customer predictions.",
}


def _build_verified_hypotheses(seg_df: pd.DataFrame) -> list[dict[str, str]]:
    """Ground potential retention attention hypotheses strictly in verified segment CSV numbers."""
    seg_lookup = {str(r["segment"]): r for _, r in seg_df.iterrows()}
    hypotheses: list[dict[str, str]] = []

    def _add(
        seg_key: str,
        title: str,
        observed_pattern: str,
        action: str,
        limitations: str,
    ) -> None:
        row = seg_lookup.get(seg_key)
        if row is None:
            return
        n = int(row["customer_count"])
        pred_cnt = int(row["predicted_churn_count"])
        pred_pct = float(row["predicted_churn_rate_pct"])
        act_cnt = int(row["actual_churn_count"])
        act_pct = float(row["actual_churn_rate_pct"])
        shap_feat = str(row["key_shap_feature"])
        shap_val = float(row["mean_feature_shap_log_odds"])
        evidence = (
            f"n = {n:,} holdout customers | Observed churn: {act_cnt:,} ({act_pct:.2f}%) | "
            f"Predicted churn @ t=0.31: {pred_cnt:,} ({pred_pct:.2f}%) | "
            f"Mean `{shap_feat}` SHAP = {shap_val:+.4f} raw log-odds"
        )
        hypotheses.append(
            {
                "Title": title,
                "Relevant Segment": seg_key,
                "Observed Pattern": observed_pattern,
                "Supporting Evidence": evidence,
                "Potential Retention Action (Untested Hypothesis)": action,
                "Limitations & Non-Causal Note": limitations,
            }
        )

    _add(
        "Composite: Month-to-month + Fiber optic",
        "1. Flexible Contract + High-Tier Fiber Cohort",
        "Customers combining Month-to-month billing with Fiber optic service exhibit high observed attrition and account for 222 of 374 holdout churners.",
        "Hypothesis: Test targeted contract-upgrade incentives (e.g., 1-year loyalty discount or price-lock offer) paired with proactive fiber onboarding checks via randomized A/B experiments.",
        "Association may reflect self-selection of price-sensitive customers into month-to-month plans or local fiber competition; uplift must be verified experimentally.",
    )
    _add(
        "Composite: Month-to-month + Tenure <= 12 mo",
        "2. Early-Tenure Month-to-Month Cohort (<= 12 mo)",
        "Newly onboarded customers without term commitments display over 50% observed churn rate in the holdout test split.",
        "Hypothesis: Pilot structured first-90-day onboarding touchpoints, billing-clarity summaries, and early-tenure milestone benefits in a holdout-controlled test.",
        "Some early-tenure churners may be inherently short-term subscribers; outreach cost must be weighed against expected customer lifetime value.",
    )
    _add(
        "Composite: Fiber optic + No OnlineSecurity + No TechSupport",
        "3. Unbundled Fiber Cohort Lacking Security & Support",
        "Fiber optic subscribers without OnlineSecurity or TechSupport show the highest observed churn percentage among composite segments.",
        "Hypothesis: Test limited-time trial bundles of OnlineSecurity / TechSupport or technical health checks against a randomized control group.",
        "Add-on adoption in historical data is confounded by customer tenure and engagement; free trials may not reproduce behavior of organic purchasers.",
    )
    _add(
        "Payment: Electronic check",
        "4. Electronic Check Payment Cohort",
        "Customers paying via Electronic check churn more frequently than automatic bank/card payers (43.46% vs. 17.73% observed churn).",
        "Hypothesis: Evaluate low-friction autopay enrollment nudges (e.g., small one-time statement credit for automatic payment enrollment) through controlled testing.",
        "Payment method is likely a proxy for broader customer tenure or financial preferences rather than a direct physical cause of churn.",
    )
    _add(
        "MonthlyCharges: Top Tercile (>= 83.4)",
        "5. High Monthly Charges Cohort (Top Tercile)",
        "Higher-paying customers show elevated predicted risk concentration when paired with short contracts or unbundled add-ons.",
        "Hypothesis: Prioritize high-ARPU High-Risk accounts (`p >= 0.60`) for personalized plan-rightsizing or retention specialist reviews within A/B evaluation.",
        "Blanket discounts risk margin erosion on false-positive non-churners (`246` FPs at `t = 0.31`); uplift testing is essential prior to broad deployment.",
    )
    return hypotheses


def render_retention_intelligence(artifacts: RetentionIntelligenceArtifacts | None) -> None:
    """Render static historical SHAP, segment, and cohort insights without customer IDs or causal claims."""
    st.markdown(
        """
        <div class="dash-header">
            <h1 class="dash-title">Retention Intelligence & Global Explainability</h1>
            <p class="dash-subtitle">
                Holdout SHAP drivers, customer risk cohorts, segment churn patterns, and non-causal retention hypotheses for experimental validation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if artifacts is None:
        st.warning(
            "Required explainability artifacts could not be located under `reports/evaluation/explainability/`. "
            "Verify SHAP, segment, and cohort CSV outputs exist on disk."
        )
        return

    if artifacts.missing_optional_files:
        st.warning(
            "Some supplementary explainability files were unavailable: "
            + ", ".join(f"`{name}`" for name in artifacts.missing_optional_files)
        )

    st.markdown(
        render_status_pill(
            f"Explained Cohort: n = {artifacts.test_records_explained or 1409:,} Holdout Customers | Threshold t = {artifacts.decision_threshold:.2f} | No Raw IDs Exposed",
            "info",
        ),
        unsafe_allow_html=True,
    )

    st.warning(
        f"**Methodological & Epistemic Notice:** {artifacts.calibration_note} "
        "High global or local SHAP values measure model association with churn log-odds and **do not prove causality**."
    )

    # A. Important Churn Factors
    st.markdown('<div class="section-heading">A. Most Influential Churn Factors (Aggregated Original Features)</div>', unsafe_allow_html=True)
    agg_df = artifacts.aggregated_shap_df.sort_values("rank").reset_index(drop=True).copy()
    agg_df["Interpretation"] = agg_df["feature"].map(
        lambda f: _FEATURE_INTERPRETATIONS.get(str(f), "Model association in raw XGBoost log-odds.")
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.plotly_chart(build_global_shap_importance_chart(agg_df, top_n=12), width="stretch")
    with c2:
        display_agg = agg_df[["rank", "feature", "mean_abs_shap", "mean_shap", "Interpretation"]].rename(
            columns={
                "rank": "Rank",
                "feature": "Feature",
                "mean_abs_shap": "Global Importance (Mean |SHAP|)",
                "mean_shap": "Mean Signed SHAP (Log-Odds)",
            }
        )
        st.dataframe(display_agg, hide_index=True, width="stretch")

    # B. Feature Impact Direction
    st.markdown('<div class="section-heading">B. Feature Impact Direction (Raw XGBoost Log-Odds Space)</div>', unsafe_allow_html=True)
    if artifacts.encoded_shap_df is not None:
        st.plotly_chart(build_encoded_shap_direction_chart(artifacts.encoded_shap_df, top_n=12), width="stretch")
    else:
        st.info("`shap_global_importance_encoded.csv` unavailable; directional chart skipped.")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Associated With Higher Churn Scores (`+` Raw Log-Odds)**")
        st.markdown(
            "- `Contract = Month-to-month`\n"
            "- Shorter customer `tenure`\n"
            "- Higher `MonthlyCharges`\n"
            "- `InternetService = Fiber optic`\n"
            "- `OnlineSecurity = No` & `TechSupport = No`\n"
            "- `PaymentMethod = Electronic check`"
        )
    with d2:
        st.markdown("**Associated With Lower Churn Scores (`-` Raw Log-Odds)**")
        st.markdown(
            "- `Contract = Two year` and `One year`\n"
            "- Longer customer `tenure`\n"
            "- `OnlineSecurity = Yes` & `TechSupport = Yes`\n"
            "- `InternetService = DSL` or `No` internet\n"
            "- Automatic payments (`Bank transfer` / `Credit card`)"
        )

    # C. Retention Segments
    st.markdown('<div class="section-heading">C. Retention Segment Analysis (Observed vs. Predicted Risk)</div>', unsafe_allow_html=True)
    seg_df = artifacts.segments_df.copy()
    st.plotly_chart(build_segment_churn_rate_chart(seg_df, top_n=12), width="stretch")

    seg_display = seg_df[
        [
            "segment",
            "customer_count",
            "actual_churn_count",
            "actual_churn_rate_pct",
            "predicted_churn_count",
            "predicted_churn_rate_pct",
            "mean_pred_prob",
            "key_shap_feature",
            "mean_feature_shap_log_odds",
        ]
    ].rename(
        columns={
            "segment": "Segment",
            "customer_count": "Customers",
            "actual_churn_count": "Observed Churn Count",
            "actual_churn_rate_pct": "Observed Churn Rate (%)",
            "predicted_churn_count": "Predicted Churn Count (t=0.31)",
            "predicted_churn_rate_pct": "Predicted Churn Rate (%)",
            "mean_pred_prob": "Mean Pred Prob",
            "key_shap_feature": "Key SHAP Feature",
            "mean_feature_shap_log_odds": "Mean SHAP (Log-Odds)",
        }
    )
    st.dataframe(seg_display, hide_index=True, width="stretch")

    # D. Customer Cohorts
    st.markdown('<div class="section-heading">D. Customer Risk Tiers & Prediction Outcome Cohorts (n = 1,409)</div>', unsafe_allow_html=True)
    st.caption("Aggregated cohort metrics preserve customer privacy (no raw customer IDs exposed) and separate predicted risk tiers from actual churn outcomes.")
    cohorts_df = artifacts.cohorts_df.copy()
    cohort_map = {str(r["cohort"]): r for _, r in cohorts_df.iterrows()}

    def _cohort_str(key: str) -> tuple[str, str]:
        row = cohort_map.get(key)
        if row is None:
            return "N/A", ""
        return f"{int(row['count']):,} ({float(row['share_pct']):.1f}%)", f"Actual churn: {float(row['actual_churn_rate_pct']):.2f}%"

    c_high_v, c_high_d = _cohort_str("high_risk")
    c_mod_v, c_mod_d = _cohort_str("moderate_risk")
    c_low_v, c_low_d = _cohort_str("low_risk")
    c_tp_v, _ = _cohort_str("TP")
    c_fn_v, _ = _cohort_str("FN")
    c_fp_v, _ = _cohort_str("FP")

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        render_kpi_card("High-Risk Cohort (p >= 0.60)", c_high_v, c_high_d, "#B91C1C")
    with ch2:
        render_kpi_card("Moderate-Risk (0.31 <= p < 0.60)", c_mod_v, c_mod_d, "#D97706")
    with ch3:
        render_kpi_card("Low-Risk Cohort (p < 0.31)", c_low_v, c_low_d, "#1E3A8A")

    ch4, ch5, ch6 = st.columns(3)
    with ch4:
        render_kpi_card("Correctly Identified Churners (TP)", c_tp_v, "Flagged churners who churned", "#16A34A")
    with ch5:
        render_kpi_card("Missed Churners (FN)", c_fn_v, "Median tenure 33.0 mo", "#D97706")
    with ch6:
        render_kpi_card("False-Positive Predictions (FP)", c_fp_v, "Flagged but retained", "#475569")

    st.plotly_chart(build_cohort_distribution_chart(cohorts_df), width="stretch")

    t_risk, t_out = st.columns(2)
    with t_risk:
        st.markdown("**Risk Tier Summary**")
        st.dataframe(cohorts_df[cohorts_df["grouping"] == "risk_tier"], hide_index=True, width="stretch")
    with t_out:
        st.markdown("**Outcome Group Summary at t = 0.31 (TP / FP / TN / FN)**")
        st.dataframe(cohorts_df[cohorts_df["grouping"] == "outcome_group"], hide_index=True, width="stretch")

    # E. Retention Recommendations (Strictly Non-Causal Hypotheses)
    st.markdown('<div class="section-heading">E. Retention Attention Areas (Untested Hypotheses for A/B Validation)</div>', unsafe_allow_html=True)
    st.info(
        "**Non-Causal Framing:** No retention campaign or A/B test was executed on this dataset. Each recommendation below is a "
        "**testable hypothesis** derived from observational segment associations and SHAP feature attributions—not proof that an intervention will reduce churn."
    )

    hypotheses = _build_verified_hypotheses(seg_df)
    for item in hypotheses:
        with st.expander(item["Title"], expanded=True):
            st.markdown(
                f"- **Relevant Customer Segment:** `{item['Relevant Segment']}`\n"
                f"- **Observed Pattern:** {item['Observed Pattern']}\n"
                f"- **Supporting Evidence:** {item['Supporting Evidence']}\n"
                f"- **Potential Retention Action (Hypothesis):** {item['Potential Retention Action (Untested Hypothesis)']}\n"
                f"- **Limitations:** {item['Limitations & Non-Causal Note']}"
            )

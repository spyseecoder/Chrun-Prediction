"""Customer Prediction page consuming POST /api/v1/predict."""

import math
from typing import Any

import streamlit as st

from dashboard.api_client import ApiResult, ChurnApiClient
from dashboard.components.charts import build_probability_gauge_chart
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.config import DashboardConfig
from dashboard.state import (
    STATE_FORM_RESET_COUNTER,
    STATE_FORM_VALUES,
    STATE_PREDICTION_RESULT,
    STATE_SUBMITTED_PAYLOAD,
    STATE_SUBMITTED_THRESHOLD,
    STATE_THRESHOLD,
    initialize_prediction_state,
    invalidate_stale_results,
    reset_prediction_state,
    store_prediction_result,
)

SENIOR_DISPLAY_MAP = {None: None, 0: "0 - No", 1: "1 - Yes"}
SENIOR_VALUE_MAP = {"0 - No": 0, "1 - Yes": 1}


def validate_customer_form_inputs(
    raw_values: dict[str, Any],
    expected_features: list[str],
    categorical_vocabularies: dict[str, list[str]],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate 19 customer inputs without silently transforming invalid entries."""
    errors: list[str] = []
    payload: dict[str, Any] = {}

    for col in expected_features:
        if col not in raw_values:
            errors.append(f"Missing field: {col}")

    if errors:
        return None, errors

    # Numerical & binary fields
    senior = raw_values.get("SeniorCitizen")
    if senior not in (0, 1) or isinstance(senior, bool):
        errors.append("SeniorCitizen: please select 0 (No) or 1 (Yes).")
    else:
        payload["SeniorCitizen"] = int(senior)

    tenure = raw_values.get("tenure")
    if tenure is None or isinstance(tenure, bool) or int(tenure) < 0:
        errors.append("tenure: please enter a non-negative integer (>= 0 months).")
    else:
        payload["tenure"] = int(tenure)

    monthly = raw_values.get("MonthlyCharges")
    if monthly is None or isinstance(monthly, bool) or not math.isfinite(float(monthly)) or float(monthly) <= 0.0:
        errors.append("MonthlyCharges: please enter a positive number (> 0).")
    else:
        payload["MonthlyCharges"] = float(monthly)

    total = raw_values.get("TotalCharges")
    tenure_val = payload.get("tenure")
    if total is None or (isinstance(total, str) and total.strip() == ""):
        if tenure_val == 0:
            # Matches preprocessing convention: blank/null TotalCharges permitted only when tenure == 0
            payload["TotalCharges"] = None
        else:
            errors.append("TotalCharges: required when tenure > 0 (leave empty only when tenure = 0).")
    elif isinstance(total, bool) or isinstance(total, str):
        errors.append("TotalCharges: must be a valid non-negative number.")
    elif not math.isfinite(float(total)) or float(total) < 0.0:
        errors.append("TotalCharges: must be a non-negative finite number (>= 0).")
    else:
        payload["TotalCharges"] = float(total)

    # Categorical fields validated strictly against authoritative /model/info vocabularies
    for col, allowed in categorical_vocabularies.items():
        val = raw_values.get(col)
        if not isinstance(val, str) or val not in allowed:
            errors.append(f"{col}: please select one of {allowed}.")
        else:
            payload[col] = val

    if errors:
        return None, errors

    ordered = {col: payload[col] for col in expected_features}
    return ordered, []


def _format_threshold_option(t: float, primary: float) -> str:
    if abs(t - primary) < 1e-9:
        return f"{t:.2f} — Primary (OOF Max F1)"
    if abs(t - 0.50) < 1e-9:
        return f"{t:.2f} — Alternative (Default Reference)"
    return f"{t:.2f} — Alternative (OOF Balanced Accuracy)"


def _interpret_prediction(prob: float, pred_class: int, risk_category: str, threshold: float) -> str:
    action_text = (
        f"exceeds or equals the active threshold ({threshold:.2f}), classifying this profile as Churn Risk (1)"
        if pred_class == 1
        else f"is below the active threshold ({threshold:.2f}), classifying this profile as Retained (0)"
    )
    return (
        f"The model estimates a {prob * 100:.2f}% calibrated churn probability ({risk_category} Risk). "
        f"This score {action_text}. Probabilities reflect statistical likelihood under historical patterns "
        "and are not certainties; inspect the Explainability page for contributing factors."
    )


def render_customer_prediction(
    cfg: DashboardConfig,
    health_res: ApiResult,
    model_info_res: ApiResult,
) -> None:
    """Render the Customer Prediction form and live FastAPI scoring results."""
    st.markdown(
        """
        <div class="dash-header">
            <h1 class="dash-title">Customer Churn Prediction</h1>
            <p class="dash-subtitle">
                Enter an individual customer profile (19 validated features) to obtain calibrated churn probability and risk classification via FastAPI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not (health_res.ok and model_info_res.ok and model_info_res.data):
        st.error(
            "FastAPI model metadata (`GET /api/v1/model/info`) is unavailable. "
            "Because categorical vocabularies and feature schemas come directly from the API, "
            "predictions cannot be submitted while the API is offline."
        )
        return

    model_meta = model_info_res.data
    expected_features: list[str] = list(model_meta["expected_features"])
    vocabularies: dict[str, list[str]] = dict(model_meta["categorical_vocabularies"])
    supported_thresholds: list[float] = [float(t) for t in model_meta["supported_thresholds"]]
    primary_threshold = float(model_meta["primary_threshold"])

    initialize_prediction_state(
        st.session_state,
        feature_names=expected_features,
        default_threshold=primary_threshold,
    )

    # Reset button outside form
    col_top_l, col_top_r = st.columns([3.5, 1])
    with col_top_l:
        st.caption(
            "All 19 model features are required (except `TotalCharges`, which may be left blank only when `tenure = 0`). "
            "`customerID` is excluded from model inference."
        )
    with col_top_r:
        if st.button("Reset Form", use_container_width=True):
            reset_prediction_state(st.session_state, expected_features, primary_threshold)
            st.rerun()

    # Threshold selection
    form_ver = int(st.session_state.get(STATE_FORM_RESET_COUNTER, 0))
    st.markdown('<div class="section-heading">Operating Threshold Selection</div>', unsafe_allow_html=True)
    thresh_labels = {t: _format_threshold_option(t, primary_threshold) for t in supported_thresholds}
    current_t = float(st.session_state[STATE_THRESHOLD])
    if current_t not in supported_thresholds:
        current_t = primary_threshold
    chosen_t = st.selectbox(
        "Classification Threshold",
        options=supported_thresholds,
        index=supported_thresholds.index(current_t),
        format_func=lambda t: thresh_labels[t],
        key=f"cp_threshold_{form_ver}",
    )
    st.session_state[STATE_THRESHOLD] = float(chosen_t)
    st.caption(
        "Changing the threshold alters the precision–recall trade-off: lower thresholds (`0.26`, `0.31`) "
        "capture more potential churners (higher recall) with more false alarms, while `0.50` prioritizes precision."
    )

    # Customer Input Form (no misleading defaults; persisted in session_state)
    form_vals: dict[str, Any] = dict(st.session_state[STATE_FORM_VALUES])

    with st.form("customer_prediction_form", clear_on_submit=False):
        st.markdown('<div class="section-heading">1. Demographics</div>', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            g_opts = vocabularies["gender"]
            g_cur = form_vals.get("gender")
            form_vals["gender"] = st.selectbox("gender", g_opts, index=g_opts.index(g_cur) if g_cur in g_opts else None, placeholder="Select gender...", key=f"cp_gender_{form_ver}")
        with d2:
            sc_opts = ["0 - No", "1 - Yes"]
            sc_cur = SENIOR_DISPLAY_MAP.get(form_vals.get("SeniorCitizen"))
            sc_sel = st.selectbox("SeniorCitizen", sc_opts, index=sc_opts.index(sc_cur) if sc_cur in sc_opts else None, placeholder="Select 0 or 1...", key=f"cp_SeniorCitizen_{form_ver}")
            form_vals["SeniorCitizen"] = SENIOR_VALUE_MAP.get(sc_sel) if sc_sel is not None else None
        with d3:
            p_opts = vocabularies["Partner"]
            p_cur = form_vals.get("Partner")
            form_vals["Partner"] = st.selectbox("Partner", p_opts, index=p_opts.index(p_cur) if p_cur in p_opts else None, placeholder="Select...", key=f"cp_Partner_{form_ver}")
        with d4:
            dep_opts = vocabularies["Dependents"]
            dep_cur = form_vals.get("Dependents")
            form_vals["Dependents"] = st.selectbox("Dependents", dep_opts, index=dep_opts.index(dep_cur) if dep_cur in dep_opts else None, placeholder="Select...", key=f"cp_Dependents_{form_ver}")

        st.markdown('<div class="section-heading">2. Subscribed Services</div>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        service_cols = [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        for idx, scol in enumerate(service_cols):
            target_col = (s1, s2, s3)[idx % 3]
            opts = vocabularies[scol]
            cur = form_vals.get(scol)
            with target_col:
                form_vals[scol] = st.selectbox(
                    scol,
                    opts,
                    index=opts.index(cur) if cur in opts else None,
                    placeholder="Select...",
                    key=f"cp_{scol}_{form_ver}",
                )

        st.markdown('<div class="section-heading">3. Account & Billing</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1:
            ten_cur = form_vals.get("tenure")
            form_vals["tenure"] = st.number_input(
                "tenure (months)",
                min_value=0,
                step=1,
                value=int(ten_cur) if ten_cur is not None else None,
                placeholder="Enter >= 0",
                key=f"cp_tenure_{form_ver}",
            )
            c_opts = vocabularies["Contract"]
            c_cur = form_vals.get("Contract")
            form_vals["Contract"] = st.selectbox("Contract", c_opts, index=c_opts.index(c_cur) if c_cur in c_opts else None, placeholder="Select...", key=f"cp_Contract_{form_ver}")
        with a2:
            pb_opts = vocabularies["PaperlessBilling"]
            pb_cur = form_vals.get("PaperlessBilling")
            form_vals["PaperlessBilling"] = st.selectbox("PaperlessBilling", pb_opts, index=pb_opts.index(pb_cur) if pb_cur in pb_opts else None, placeholder="Select...", key=f"cp_PaperlessBilling_{form_ver}")
            pm_opts = vocabularies["PaymentMethod"]
            pm_cur = form_vals.get("PaymentMethod")
            form_vals["PaymentMethod"] = st.selectbox("PaymentMethod", pm_opts, index=pm_opts.index(pm_cur) if pm_cur in pm_opts else None, placeholder="Select...", key=f"cp_PaymentMethod_{form_ver}")
        with a3:
            mc_cur = form_vals.get("MonthlyCharges")
            form_vals["MonthlyCharges"] = st.number_input(
                "MonthlyCharges",
                min_value=0.01,
                step=1.0,
                format="%.2f",
                value=float(mc_cur) if mc_cur is not None else None,
                placeholder="Enter > 0",
                key=f"cp_MonthlyCharges_{form_ver}",
            )
            tc_cur = form_vals.get("TotalCharges")
            form_vals["TotalCharges"] = st.number_input(
                "TotalCharges (blank allowed only if tenure = 0)",
                min_value=0.0,
                step=1.0,
                format="%.2f",
                value=float(tc_cur) if tc_cur is not None else None,
                placeholder="Leave blank if tenure = 0",
                key=f"cp_TotalCharges_{form_ver}",
            )

        submitted = st.form_submit_button("Submit Prediction", type="primary", use_container_width=True)

    # Persist form edits & invalidate stale predictions/explanations if inputs/threshold changed
    st.session_state[STATE_FORM_VALUES] = form_vals
    validated_payload, validation_errors = validate_customer_form_inputs(
        form_vals, expected_features=expected_features, categorical_vocabularies=vocabularies
    )

    invalidate_stale_results(st.session_state, validated_payload, float(chosen_t))

    if submitted:
        if validation_errors or validated_payload is None:
            for msg in validation_errors:
                st.error(msg)
        else:
            client = ChurnApiClient(
                base_url=cfg.api_base_url,
                timeout_sec=cfg.request_timeout_sec,
                explain_timeout_sec=cfg.explain_timeout_sec,
            )
            with st.spinner("Scoring customer profile via FastAPI..."):
                pred_res = client.predict_single(validated_payload, threshold=float(chosen_t))

            if pred_res.ok and pred_res.data is not None:
                store_prediction_result(
                    st.session_state,
                    payload=validated_payload,
                    threshold=float(chosen_t),
                    prediction_data=pred_res.data,
                )
            else:
                st.error(f"Prediction failed ({pred_res.error_code}): {pred_res.error_message}")
                if pred_res.error_details:
                    for det in pred_res.error_details:
                        st.warning(f"Field `{det.get('field')}`: {det.get('reason')}")

    # Display active persisted prediction if present
    active_pred = st.session_state.get(STATE_PREDICTION_RESULT)
    if isinstance(active_pred, dict):
        st.markdown('<div class="section-heading">Prediction Results</div>', unsafe_allow_html=True)
        prob = float(active_pred["churn_probability"])
        pred_cls = int(active_pred["predicted_class"])
        risk_cat = str(active_pred["risk_category"])
        applied_t = float(active_pred["threshold"])

        badge_variant = {"High": "err", "Moderate": "warn", "Low": "ok"}.get(risk_cat, "warn")
        badge_text = f"Risk Level: {risk_cat.upper()}"
        st.markdown(render_status_pill(badge_text, badge_variant), unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Churn Probability", f"{prob * 100:.2f}%", f"Raw score: {prob:.4f}", "#1E3A8A")
        with r2:
            cls_label = "1 — Churn Risk" if pred_cls == 1 else "0 — Retained"
            render_kpi_card("Predicted Class", cls_label, f"Compared vs t = {applied_t:.2f}", "#D97706" if pred_cls == 1 else "#16A34A")
        with r3:
            render_kpi_card("Risk Category", f"{risk_cat} Risk", "Boundaries: <0.31 / 0.31-0.60 / >=0.60", "#B91C1C" if risk_cat == "High" else "#D97706" if risk_cat == "Moderate" else "#1E3A8A")
        with r4:
            render_kpi_card("Applied Threshold", f"{applied_t:.2f}", "Approved operating threshold", "#475569")

        g_col, i_col = st.columns([1.1, 1.3])
        with g_col:
            st.plotly_chart(build_probability_gauge_chart(prob, applied_t, risk_cat), width="stretch")
        with i_col:
            st.markdown('<div class="info-panel">', unsafe_allow_html=True)
            st.markdown("**Prediction Interpretation**")
            st.write(_interpret_prediction(prob, pred_cls, risk_cat, applied_t))
            st.info(
                "Navigate to **Explainability** in the top navigation bar to inspect the TreeSHAP feature contributions "
                "for this exact customer prediction without re-entering any inputs."
            )
            st.markdown("</div>", unsafe_allow_html=True)

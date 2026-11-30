"""Sidebar navigation and live API status panel."""

from dataclasses import dataclass

import streamlit as st

from dashboard.api_client import ApiResult
from dashboard.components.metric_cards import render_status_pill
from dashboard.config import DashboardConfig


@dataclass(frozen=True)
class NavItem:
    """Navigation entry descriptor."""

    key: str
    label: str
    implemented: bool


NAV_ITEMS: tuple[NavItem, ...] = (
    NavItem("overview", "Overview", True),
    NavItem("customer_prediction", "Customer Prediction", True),
    NavItem("explainability", "Explainability", True),
    NavItem("batch_prediction", "Batch Prediction", True),
    NavItem("model_performance", "Model Performance", True),
    NavItem("retention_intelligence", "Retention Intelligence", True),
)


def render_sidebar(cfg: DashboardConfig, health_res: ApiResult) -> NavItem:
    """Render sidebar navigation, API connectivity status, and cache refresh."""
    with st.sidebar:
        st.markdown("### Retention Intelligence")
        st.caption("Churn Scoring & Analytics Portal")
        st.markdown("---")

        labels = [item.label for item in NAV_ITEMS]
        selected_label = st.radio("Navigation", labels, index=0)
        selected_item = next(item for item in NAV_ITEMS if item.label == selected_label)

        st.markdown("---")
        st.markdown("**API Connection**")
        if health_res.ok and health_res.data:
            loaded = health_res.data.get("model_loaded", False)
            pill = render_status_pill("API Connected" if loaded else "Model Degraded", "ok" if loaded else "warn")
        elif health_res.error_code == "MODEL_UNAVAILABLE":
            pill = render_status_pill("API Degraded (503)", "warn")
        else:
            pill = render_status_pill("API Offline", "err")

        st.markdown(pill, unsafe_allow_html=True)
        st.caption(f"Endpoint: `{cfg.api_base_url}`")

        if st.button("Refresh API Status"):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.caption(f"Primary Threshold: `{cfg.primary_threshold:.2f}`")
        st.caption("Model Serving: FastAPI `/api/v1`")

    return selected_item

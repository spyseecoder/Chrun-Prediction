"""Top navigation bar, brand header, and live API status bar."""

from dataclasses import dataclass
import html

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


def render_navbar(cfg: DashboardConfig, health_res: ApiResult) -> NavItem:
    """Render top brand/telemetry bar and horizontal pill navigation."""
    with st.container(key="top_navbar"):
        brand_col, status_col, refresh_col = st.columns(
            [5.2, 3.0, 1.8],
            vertical_alignment="center",
        )

        with brand_col:
            st.markdown(
                """
                <div class="nav-brand">
                    <div class="nav-brand-badge">RI</div>
                    <div class="nav-brand-copy">
                        <div class="nav-brand-title">
                            Retention Intelligence
                            <span class="nav-env-tag">FastAPI /api/v1</span>
                        </div>
                        <div class="nav-brand-sub">
                            Customer Churn Scoring, Threshold Calibration &amp; Explainable Analytics
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with status_col:
            if health_res.ok and health_res.data:
                loaded = health_res.data.get("model_loaded", False)
                pill = render_status_pill(
                    "API Connected" if loaded else "Model Degraded",
                    "ok" if loaded else "warn",
                )
            elif health_res.error_code == "MODEL_UNAVAILABLE":
                pill = render_status_pill("API Degraded (503)", "warn")
            else:
                pill = render_status_pill("API Offline", "err")

            safe_thresh = html.escape(f"{cfg.primary_threshold:.2f}")
            safe_url = html.escape(cfg.api_base_url)
            st.markdown(
                f"""
                <div class="nav-telemetry" title="Endpoint: {safe_url}">
                    <span class="nav-meta-chip">Threshold &tau; = {safe_thresh}</span>
                    {pill}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with refresh_col:
            if st.button("Refresh API Status", key="nav_refresh_api_status", width="stretch"):
                st.cache_data.clear()
                st.rerun()

        st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)

        labels = [item.label for item in NAV_ITEMS]
        selected_label = st.radio(
            "Navigation",
            labels,
            index=0,
            horizontal=True,
            label_visibility="collapsed",
        )
        selected_item = next(item for item in NAV_ITEMS if item.label == selected_label)

    return selected_item

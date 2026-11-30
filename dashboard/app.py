"""Streamlit application entry point for Customer Churn Prediction & Retention Intelligence."""

from pathlib import Path
import sys

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for _path in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dashboard.api_client import ApiResult, ChurnApiClient  # noqa: E402
from dashboard.components.sidebar import render_sidebar  # noqa: E402
from dashboard.config import (  # noqa: E402
    DashboardConfig,
    OverviewArtifacts,
    load_dashboard_config,
    load_overview_artifacts,
)
from dashboard.insights_loader import (  # noqa: E402
    ModelPerformanceArtifacts,
    RetentionIntelligenceArtifacts,
    load_model_performance_artifacts,
    load_retention_intelligence_artifacts,
)
from dashboard.pages.batch_prediction import render_batch_prediction  # noqa: E402
from dashboard.pages.customer_prediction import render_customer_prediction  # noqa: E402
from dashboard.pages.model_performance import render_model_performance  # noqa: E402
from dashboard.pages.overview import render_overview  # noqa: E402
from dashboard.pages.prediction_explanation import render_prediction_explanation  # noqa: E402
from dashboard.pages.retention_intelligence import render_retention_intelligence  # noqa: E402


def _load_custom_css(css_path: Path) -> None:
    """Inject custom dashboard CSS from dashboard/assets/style.css."""
    if css_path.is_file():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _fetch_health_status(cfg: DashboardConfig) -> ApiResult:
    """Fetch FastAPI health status using TTL caching for the sidebar indicator."""

    @st.cache_data(ttl=cfg.health_cache_ttl_sec, show_spinner=False)
    def _cached_health(_base_url: str, _timeout: float) -> ApiResult:
        client = ChurnApiClient(
            base_url=_base_url,
            timeout_sec=_timeout,
            explain_timeout_sec=cfg.explain_timeout_sec,
        )
        return client.health_check()

    return _cached_health(cfg.api_base_url, cfg.request_timeout_sec)


def _fetch_model_info(cfg: DashboardConfig, health_res: ApiResult) -> ApiResult:
    """Fetch /api/v1/model/info only for pages requiring live model metadata or schemas."""
    if not health_res.ok:
        return ApiResult(
            ok=False,
            status_code=health_res.status_code,
            data=None,
            error_code=health_res.error_code,
            error_message=health_res.error_message,
        )

    @st.cache_data(ttl=cfg.health_cache_ttl_sec, show_spinner=False)
    def _cached_info(_base_url: str, _timeout: float) -> ApiResult:
        client = ChurnApiClient(
            base_url=_base_url,
            timeout_sec=_timeout,
            explain_timeout_sec=cfg.explain_timeout_sec,
        )
        return client.get_model_info()

    return _cached_info(cfg.api_base_url, cfg.request_timeout_sec)


def _load_cached_overview_artifacts(cfg: DashboardConfig) -> OverviewArtifacts | None:
    """Load static holdout test evaluation artifacts cleanly."""

    @st.cache_data(show_spinner=False)
    def _cached_load(summary_path_str: str, primary_thresh: float) -> OverviewArtifacts | None:
        return load_overview_artifacts(Path(summary_path_str), primary_threshold=primary_thresh)

    return _cached_load(str(cfg.final_eval_summary_path), cfg.primary_threshold)


def _load_cached_model_performance_artifacts(cfg: DashboardConfig) -> ModelPerformanceArtifacts | None:
    """Load static evaluation artifacts cleanly without API calls."""

    @st.cache_data(show_spinner=False)
    def _cached_load(eval_dir_str: str, final_dir_str: str) -> ModelPerformanceArtifacts | None:
        return load_model_performance_artifacts(
            evaluation_dir=Path(eval_dir_str),
            final_test_dir=Path(final_dir_str),
            project_root=_PROJECT_ROOT,
        )

    return _cached_load(str(cfg.evaluation_dir), str(cfg.final_test_dir))


def _load_cached_retention_artifacts(cfg: DashboardConfig) -> RetentionIntelligenceArtifacts | None:
    """Load static explainability and segment artifacts cleanly without API calls."""

    @st.cache_data(show_spinner=False)
    def _cached_load(explain_dir_str: str) -> RetentionIntelligenceArtifacts | None:
        return load_retention_intelligence_artifacts(
            explainability_dir=Path(explain_dir_str),
            project_root=_PROJECT_ROOT,
        )

    return _cached_load(str(cfg.explainability_dir))


def main() -> None:
    """Configure page, render sidebar navigation, and dispatch active view."""
    cfg = load_dashboard_config(_PROJECT_ROOT)
    st.set_page_config(
        page_title=cfg.title,
        layout=cfg.layout,  # type: ignore[arg-type]
        initial_sidebar_state="expanded",
    )
    _load_custom_css(_PROJECT_ROOT / "dashboard" / "assets" / "style.css")

    health_res = _fetch_health_status(cfg)
    selected_nav = render_sidebar(cfg, health_res)

    if selected_nav.key == "overview":
        model_info_res = _fetch_model_info(cfg, health_res)
        artifacts = _load_cached_overview_artifacts(cfg)
        render_overview(cfg, health_res, model_info_res, artifacts)
    elif selected_nav.key == "customer_prediction":
        model_info_res = _fetch_model_info(cfg, health_res)
        render_customer_prediction(cfg, health_res, model_info_res)
    elif selected_nav.key == "explainability":
        render_prediction_explanation(cfg, health_res)
    elif selected_nav.key == "batch_prediction":
        model_info_res = _fetch_model_info(cfg, health_res)
        render_batch_prediction(cfg, health_res, model_info_res)
    elif selected_nav.key == "model_performance":
        perf_artifacts = _load_cached_model_performance_artifacts(cfg)
        render_model_performance(perf_artifacts)
    elif selected_nav.key == "retention_intelligence":
        ret_artifacts = _load_cached_retention_artifacts(cfg)
        render_retention_intelligence(ret_artifacts)


if __name__ == "__main__":
    main()

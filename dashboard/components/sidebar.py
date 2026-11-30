"""Compatibility navigation module delegating to top navbar component."""

from dashboard.api_client import ApiResult
from dashboard.components.navbar import NAV_ITEMS, NavItem, render_navbar
from dashboard.config import DashboardConfig


def render_sidebar(cfg: DashboardConfig, health_res: ApiResult) -> NavItem:
    """Delegate navigation rendering to the top navbar component."""
    return render_navbar(cfg, health_res)


__all__ = ["NAV_ITEMS", "NavItem", "render_navbar", "render_sidebar"]

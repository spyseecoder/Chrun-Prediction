"""KPI cards and status indicator rendering helpers."""

import html
import streamlit as st


def render_kpi_card(label: str, value: str, caption: str = "", accent_color: str = "#1D4ED8") -> None:
    """Render a clean styled KPI card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_caption = html.escape(caption)
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent_color};">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-caption">{safe_caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_pill(text: str, variant: str = "ok") -> str:
    """Return an HTML status pill badge ('ok', 'warn', 'err', or 'info')."""
    cls_map = {"ok": "status-ok", "warn": "status-warn", "err": "status-err", "info": "status-info"}
    cls = cls_map.get(variant, "status-warn")
    return f'<span class="status-pill {cls}">{html.escape(text)}</span>'

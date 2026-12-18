"""
Reusable fintech UI components and Plotly dark theme styling for TradingWithOm AI.
"""

from __future__ import annotations

import html
import math
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

from config import COLORS


def format_currency(value: float, currency: str = "INR", show_sign: bool = False) -> str:
    """Format INR (₹) or USD ($) cleanly with Indian/Western grouping approximation."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    symbol = "₹" if str(currency).upper() == "INR" else "$"
    sign = ""
    if value < 0:
        sign = "-"
    elif show_sign and value > 0:
        sign = "+"
    abs_val = abs(float(value))
    return f"{sign}{symbol}{abs_val:,.2f}"


def format_number(value: float, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if isinstance(value, float) and math.isnan(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}"


def render_page_header(title: str, subtitle: str, badge_text: Optional[str] = None, badge_kind: str = "primary") -> None:
    """Render a consistent, sleek fintech page header."""
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="badge badge-{html.escape(badge_kind)}">{html.escape(badge_text)}</span>'
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    tone: str = "default",
    accent_color: Optional[str] = None,
) -> None:
    """Render a styled dark-theme KPI card."""
    val_cls = {
        "profit": "val-profit",
        "loss": "val-loss",
        "warning": "val-warning",
        "primary": "val-primary",
    }.get(tone, "")
    accent = accent_color or {
        "profit": COLORS["profit"],
        "loss": COLORS["loss"],
        "warning": COLORS["warning"],
        "primary": COLORS["primary"],
    }.get(tone, COLORS["primary"])

    sub_html = f'<div class="kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent-line" style="background:{accent};"></div>
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value {val_cls}">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-title">{html.escape(title)}</div>
            <div class="empty-state-text">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(title: str, body: str, tone: str = "primary") -> None:
    cls = tone if tone in ("profit", "loss", "warning") else ""
    st.markdown(
        f"""
        <div class="insight-card {cls}">
            <div class="insight-title">{html.escape(title)}</div>
            <div class="insight-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(text: str) -> None:
    st.markdown(f'<div class="disclaimer-bar">{html.escape(text)}</div>', unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, height: int = 360, title: Optional[str] = None) -> go.Figure:
    """Apply consistent TradingWithOm AI dark fintech layout to any Plotly figure."""
    layout_kwargs = dict(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=16, r=16, t=42 if title else 24, b=16),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor=COLORS["border"], font=dict(color=COLORS["text"])),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", linecolor=COLORS["border"], zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", linecolor=COLORS["border"], zeroline=False),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0.01)
    fig.update_layout(**layout_kwargs)
    return fig

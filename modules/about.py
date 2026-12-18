"""
About Project page for TradingWithOm AI.

All student, college, and branding details are read dynamically from `config.py`
so they can be updated from a single file.
"""

from __future__ import annotations

import streamlit as st

from config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    COLLEGE_NAME,
    DEPARTMENT,
    INTERNSHIP_DOMAIN,
    STUDENT_NAME,
)
from utils.ui import render_disclaimer, render_page_header


def render_about_page() -> None:
    render_page_header(
        "About Project",
        f"{APP_NAME} — {APP_TAGLINE} (v{APP_VERSION})",
        badge_text="Internship Project",
        badge_kind="primary",
    )

    col_meta, col_intro = st.columns([1.0, 1.5])
    with col_meta:
        with st.container(border=True):
            st.markdown("##### Academic Profile")
            st.markdown(
                f"""
                - **Project Name:** {APP_NAME}
                - **Developed By:** {STUDENT_NAME}
                - **College:** {COLLEGE_NAME}
                - **Department:** {DEPARTMENT}
                - **Internship Domain:** {INTERNSHIP_DOMAIN}
                - **Version:** {APP_VERSION}
                """
            )
            st.caption("Edit student & college details directly in `config.py`.")

    with col_intro:
        with st.container(border=True):
            st.markdown("##### Project Introduction")
            st.write(
                f"{APP_NAME} is an end-to-end fintech analytics workstation built to combine "
                "market analysis, reproducible machine learning experiments, rule-based backtesting, "
                "portfolio valuation, and psychological trade journaling inside a single free, "
                "open-source Python application."
            )
            st.markdown("##### Problem Statement")
            st.write(
                "Retail traders and finance students often scatter data across disconnected spreadsheets, "
                "charting portals, and note apps—making it hard to evaluate true risk-adjusted performance, "
                "detect behavioral mistakes, or test ML models without data leakage."
            )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("##### Objectives")
            st.markdown(
                """
                - Deliver an interactive market & technical analysis dashboard using free Python tools.
                - Implement a leakage-free Scikit-learn pipeline for next-day direction probability estimation.
                - Provide a full CRUD SQLite trading journal with automated P&L, R-multiple, and drawdown math.
                - Build a transparent rule-based trade review engine highlighting emotional and risk patterns.
                - Simulate trading strategies with realistic next-bar execution, fees, and slippage.
                """
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### Technology Stack")
            st.markdown(
                """
                - **Frontend & App Framework:** Streamlit (Custom Dark Fintech CSS)
                - **Data Processing:** Pandas, NumPy
                - **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `LogisticRegression`, `TimeSeriesSplit`)
                - **Visualization:** Plotly (Interactive Candlesticks, Heatmaps, Gauges)
                - **Market Data:** `yfinance` + Synthetic Offline Demo CSV Fallback
                - **Storage:** SQLite3 (Parameterized queries + Session Isolation for Cloud)
                """
            )

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown("##### Machine Learning Methodology")
            st.markdown(
                """
                - **Features:** Lagged returns, EMA ratios, RSI (14), MACD, rolling volatility, volume changes, momentum, and intraday range.
                - **Target:** Binary label (`1` if next trading day's close > current close, else `0`).
                - **Validation:** Strict chronological train/test split + walk-forward `TimeSeriesSplit` cross-validation.
                - **Inference Hygiene:** Latest completed candle kept strictly separate from evaluation splits.
                - **Baseline:** Always benchmarked against a naive majority-class predictor.
                """
            )
    with c4:
        with st.container(border=True):
            st.markdown("##### System Limitations & Future Enhancements")
            st.markdown(
                """
                - **Limitations:** Delayed/end-of-day market data only; no live broker order execution; ML ignores news, fundamentals, and macro sentiment; cloud session SQLite files are temporary.
                - **Future Scope:** Multi-timeframe intraday backtesting, live FX conversion rates, PDF tearsheet generator, walk-forward hyperparameter tuning, and portfolio correlation matrix / Value-at-Risk (VaR).
                """
            )

    with st.container(border=True):
        st.markdown("##### Data Sources")
        st.write(
            "Historical daily OHLCV market data is retrieved from Yahoo Finance using the free `yfinance` Python library. "
            "When live network access is unavailable or Offline Demo Mode is enabled, the application falls back to "
            "`data/demo_market.csv` and `data/demo_trades.csv`, generated deterministically with fixed random seed `42`."
        )

    render_disclaimer(
        "Educational Disclaimer: TradingWithOm AI is created strictly for academic and educational internship demonstration purposes. "
        "Nothing displayed in this application constitutes financial advice, stock tips, or a solicitation to buy or sell any security."
    )

"""
Stock Analysis page for TradingWithOm AI.

Interactive Plotly candlestick chart with toggleable EMA 9/21/50/200,
Bollinger Bands, rolling support/resistance, volume, RSI 14, MACD,
daily returns distribution, annualized volatility, and plain-language explanations.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import COLORS, MARKET_INSTRUMENTS, PERIOD_OPTIONS
from utils.indicators import INDICATOR_EXPLANATIONS, add_all_indicators, compute_summary_stats
from utils.market_data import fetch_stock_history, infer_currency
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def render_stock_analysis_page(prefer_offline: bool = False) -> None:
    render_page_header(
        "Stock Analysis",
        "Interactive candlestick charting with configurable technical indicators and volatility analytics.",
        badge_text="Technical Lab",
        badge_kind="primary",
    )

    known_symbols = [item["symbol"] for item in MARKET_INSTRUMENTS]
    default_sym = st.session_state.get("selected_stock_symbol", "RELIANCE.NS")
    if default_sym not in known_symbols:
        known_symbols = [default_sym] + known_symbols

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
        preset = c1.selectbox("Select Instrument", known_symbols, index=known_symbols.index(default_sym))
        custom_sym = c2.text_input("Or Enter Custom Symbol", placeholder="e.g. AAPL, TATAMOTORS.NS")
        period_label = c3.selectbox("Historical Period", list(PERIOD_OPTIONS.keys()), index=3)

    symbol = (custom_sym.strip().upper() if custom_sym.strip() else preset)
    st.session_state["selected_stock_symbol"] = symbol
    period_code = PERIOD_OPTIONS[period_label]
    currency = infer_currency(symbol)

    with st.spinner(f"Loading {symbol} ({period_label})..."):
        res = fetch_stock_history(symbol, period=period_code, prefer_offline=prefer_offline)

    df_raw = res["data"]
    if df_raw is None or df_raw.empty:
        render_empty_state("Data Unavailable", res["error"] or f"Could not load data for {symbol}.")
        return

    if res["is_demo"]:
        st.warning(f"Source: **{res['source']}** | Latest bar: **{res['last_timestamp']}** (Offline demonstration dataset)")
    else:
        st.caption(f"Source: **{res['source']}** | Latest bar: **{res['last_timestamp']}** | Candles: **{len(df_raw)}**")

    if len(df_raw) < 50:
        st.info(
            f"Only {len(df_raw)} candles available. Longer-period indicators (EMA 50, EMA 200) "
            "require more history and may not fully plot."
        )

    df = add_all_indicators(df_raw)
    stats = compute_summary_stats(df)

    # Indicator toggle panel
    with st.expander("Configure Technical Indicators", expanded=True):
        t1, t2, t3, t4 = st.columns(4)
        show_ema9 = t1.checkbox("EMA 9", value=True)
        show_ema21 = t2.checkbox("EMA 21", value=True)
        show_ema50 = t3.checkbox("EMA 50", value=False)
        show_ema200 = t4.checkbox("EMA 200", value=False)
        t5, t6, t7, t8 = st.columns(4)
        show_bb = t5.checkbox("Bollinger Bands", value=False)
        show_sr = t6.checkbox("Support & Resistance", value=True)
        show_rsi = t7.checkbox("RSI (14)", value=True)
        show_macd = t8.checkbox("MACD (12,26,9)", value=True)

    # Summary KPI cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Latest Close", format_currency(stats["latest_close"], currency), f"Avg Vol: {stats['avg_volume']:,.0f}")
    with k2:
        render_kpi_card(
            f"{period_label} Return",
            f"{stats['period_return_pct']:+.2f}%",
            f"Avg daily: {stats['avg_daily_return_pct']:+.3f}%",
            tone="profit" if stats["period_return_pct"] >= 0 else "loss",
        )
    with k3:
        render_kpi_card("Annualized Volatility", f"{stats['annualized_vol_pct']:.2f}%", "σ × √252", tone="warning")
    with k4:
        render_kpi_card("Period High / Low", format_currency(stats["period_high"], currency), f"Low: {format_currency(stats['period_low'], currency)}")
    with k5:
        rsi_txt = f"{stats['latest_rsi']:.1f}" if stats["latest_rsi"] is not None else "N/A"
        rsi_state = "Overbought" if (stats["latest_rsi"] or 50) >= 70 else ("Oversold" if (stats["latest_rsi"] or 50) <= 30 else "Neutral")
        render_kpi_card("RSI (14)", rsi_txt, rsi_state, tone="loss" if rsi_state == "Overbought" else ("profit" if rsi_state == "Oversold" else "primary"))

    st.write("")

    # Main Candlestick + Volume + Optional RSI / MACD Subplots
    rows = 2 + int(show_rsi) + int(show_macd)
    heights = [0.52, 0.14] + ([0.17] if show_rsi else []) + ([0.17] if show_macd else [])
    total_h = sum(heights)
    heights = [h / total_h for h in heights]

    subtitles = [f"{symbol} Price Action", "Volume"]
    if show_rsi:
        subtitles.append("RSI (14)")
    if show_macd:
        subtitles.append("MACD (12, 26, 9)")

    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=heights, subplot_titles=subtitles,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name=symbol,
            increasing_line_color=COLORS["profit"], increasing_fillcolor=COLORS["profit"],
            decreasing_line_color=COLORS["loss"], decreasing_fillcolor=COLORS["loss"],
        ),
        row=1, col=1,
    )

    if show_ema9 and df["EMA_9"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_9"], name="EMA 9", line=dict(color="#60A5FA", width=1.4)), row=1, col=1)
    if show_ema21 and df["EMA_21"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_21"], name="EMA 21", line=dict(color="#F59E0B", width=1.5)), row=1, col=1)
    if show_ema50 and df["EMA_50"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_50"], name="EMA 50", line=dict(color="#A78BFA", width=1.6)), row=1, col=1)
    if show_ema200 and df["EMA_200"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_200"], name="EMA 200", line=dict(color="#F472B6", width=1.8)), row=1, col=1)

    if show_bb and df["BB_Upper"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper", line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(59,130,246,0.06)",
        ), row=1, col=1)

    if show_sr and df["Support"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["Support"], name="Support (20D)", line=dict(color="rgba(0,200,150,0.55)", width=1.1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["Resistance"], name="Resistance (20D)", line=dict(color="rgba(255,77,109,0.55)", width=1.1, dash="dash")), row=1, col=1)

    # Volume bars
    vol_colors = np.where(df["Close"] >= df["Open"], "rgba(0,200,150,0.65)", "rgba(255,77,109,0.65)")
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors, showlegend=False), row=2, col=1)

    cur_row = 3
    if show_rsi:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI 14", line=dict(color="#38BDF8", width=1.6)), row=cur_row, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=COLORS["loss"], row=cur_row, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=COLORS["profit"], row=cur_row, col=1)
        fig.update_yaxes(range=[0, 100], row=cur_row, col=1)
        cur_row += 1

    if show_macd:
        hist_colors = np.where(df["MACD_Hist"].fillna(0) >= 0, COLORS["profit"], COLORS["loss"])
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist", marker_color=hist_colors), row=cur_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#3B82F6", width=1.5)), row=cur_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#F59E0B", width=1.4)), row=cur_row, col=1)

    apply_plotly_theme(fig, height=260 + 200 * rows)
    fig.update_layout(xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # Daily Returns & Rolling Volatility
    col_ret, col_vol = st.columns(2)
    with col_ret:
        ret_pct = (df["Daily_Return"].dropna() * 100.0)
        fig_r = go.Figure(go.Histogram(x=ret_pct, nbinsx=30, marker_color=COLORS["primary"], name="Daily Return %"))
        fig_r.add_vline(x=0, line_dash="dash", line_color=COLORS["warning"])
        apply_plotly_theme(fig_r, height=280, title="Daily Returns Distribution (%)")
        st.plotly_chart(fig_r, use_container_width=True)

    with col_vol:
        fig_v = go.Figure(go.Scatter(
            x=df.index, y=df["Volatility_20d"], mode="lines",
            line=dict(color=COLORS["warning"], width=2),
            fill="tozeroy", fillcolor="rgba(245, 158, 11, 0.12)",
        ))
        apply_plotly_theme(fig_v, height=280, title="20-Day Rolling Annualized Volatility (%)")
        st.plotly_chart(fig_v, use_container_width=True)

    # Simple language explanations
    with st.expander("Beginner-Friendly Technical Indicator Guide"):
        for name, desc in INDICATOR_EXPLANATIONS.items():
            st.markdown(f"**{name}:** {desc}")

    render_disclaimer("Technical indicators summarize historical price action and do not guarantee future price direction.")

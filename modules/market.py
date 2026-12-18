"""
Market Overview page for TradingWithOm AI.

Displays tracked indices, NSE large-cap equities, Bitcoin, and Gold Futures
with latest available prices, % change, day high/low, volume, performance
heatmap, and top gainers/losers. Always displays source & latest timestamp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import COLORS, MARKET_INSTRUMENTS
from utils.market_data import fetch_market_snapshot
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    render_disclaimer,
    render_empty_state,
    render_page_header,
)


def render_market_page(prefer_offline: bool = False) -> None:
    render_page_header(
        "Market Overview",
        "Snapshot of Indian indices, major NSE equities, Bitcoin, and Gold Futures.",
        badge_text="Offline Demo CSV" if prefer_offline else "yfinance (Delayed)",
        badge_kind="warning" if prefer_offline else "primary",
    )

    col_ctrl1, col_ctrl2 = st.columns([3, 1])
    with col_ctrl1:
        st.caption(
            "Market quotes show the latest available daily close (not real-time streaming). "
            "Cached to minimize repeated API calls."
        )
    with col_ctrl2:
        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    with st.spinner("Loading tracked market universe..."):
        snap_df, src_label, is_demo, latest_ts = fetch_market_snapshot(prefer_offline=prefer_offline)

    if snap_df.empty:
        render_empty_state(
            "Market data unavailable",
            "Unable to load live yfinance data or the offline demo CSV dataset. Check your internet connection or toggle Offline Demo Mode in the sidebar.",
        )
        return

    badge_str = f"Source: {src_label}  •  Latest available session: {latest_ts}"
    if is_demo or "Demo" in src_label:
        st.warning(f"{badge_str} (Offline Demonstration Data — synthetic OHLCV prices)")
    else:
        st.info(badge_str)

    # Indices & Global Benchmark Cards
    st.markdown("#### Key Indices & Benchmarks")
    key_syms = ["^NSEI", "^NSEBANK", "^BSESN", "BTC-USD", "GC=F"]
    key_df = snap_df[snap_df["symbol"].isin(key_syms)]
    if not key_df.empty:
        cols = st.columns(len(key_df))
        for col, (_, row) in zip(cols, key_df.iterrows()):
            is_up = row["change_pct"] >= 0
            chg_color = COLORS["profit"] if is_up else COLORS["loss"]
            arrow = "▲" if is_up else "▼"
            with col:
                st.markdown(
                    f"""
                    <div class="ticker-card">
                        <div class="ticker-sym">{row['name']}</div>
                        <div class="ticker-name">{row['symbol']} • {row['category']}</div>
                        <div class="ticker-price">{format_currency(row['price'], row['currency'])}</div>
                        <div class="ticker-chg" style="color:{chg_color};">
                            {arrow} {row['change']:+,.2f} ({row['change_pct']:+.2f}%)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.write("")
    col_hm, col_gl = st.columns([1.35, 1])

    with col_hm:
        hm_df = snap_df.copy()
        hm_df["abs_weight"] = np.maximum(0.8, np.abs(hm_df["change_pct"]) + 1.0)
        hm_df["label"] = hm_df["name"] + "<br>" + hm_df["change_pct"].apply(lambda v: f"{v:+.2f}%")
        fig_hm = px.treemap(
            hm_df,
            path=["category", "label"],
            values="abs_weight",
            color="change_pct",
            color_continuous_scale=[COLORS["loss"], "#1E293B", COLORS["profit"]],
            color_continuous_midpoint=0.0,
        )
        fig_hm.update_traces(
            textfont=dict(size=12, color="#F8FAFC"),
            hovertemplate="<b>%{label}</b><br>Change: %{color:+.2f}%<extra></extra>",
        )
        apply_plotly_theme(fig_hm, height=360, title="Market Performance Heatmap (% Change)")
        fig_hm.update_layout(coloraxis_colorbar=dict(title="% Chg"))
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_gl:
        sorted_df = snap_df.sort_values("change_pct", ascending=False)
        top_gainers = sorted_df.head(5)
        top_losers = sorted_df.tail(5).sort_values("change_pct", ascending=True)

        tab_g, tab_l = st.tabs(["Top Gainers", "Top Losers"])
        with tab_g:
            g_tbl = top_gainers[["symbol", "name", "price", "currency", "change_pct"]].copy()
            g_tbl.columns = ["Symbol", "Instrument", "Price", "Cur", "Chg %"]
            st.dataframe(g_tbl, use_container_width=True, hide_index=True, height=250)
        with tab_l:
            l_tbl = top_losers[["symbol", "name", "price", "currency", "change_pct"]].copy()
            l_tbl.columns = ["Symbol", "Instrument", "Price", "Cur", "Chg %"]
            st.dataframe(l_tbl, use_container_width=True, hide_index=True, height=250)

    # Full tracked universe table
    st.markdown("#### Full Tracked Universe")
    table_df = snap_df[[
        "symbol", "name", "category", "currency", "price", "change",
        "change_pct", "day_high", "day_low", "volume", "last_date", "source",
    ]].copy()
    table_df.columns = [
        "Symbol", "Name", "Category", "Currency", "Latest Price", "Change",
        "Change %", "Day High", "Day Low", "Volume", "Session Date", "Source",
    ]
    st.dataframe(table_df, use_container_width=True, hide_index=True, height=440)

    render_disclaimer(
        "Data disclaimer: Quotes are sourced from Yahoo Finance via yfinance (delayed/end-of-day) or "
        "a synthetic offline CSV fallback. Not intended for live trade execution."
    )

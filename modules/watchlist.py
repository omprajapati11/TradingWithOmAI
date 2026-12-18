"""
Watchlist page for TradingWithOm AI.

Allows adding/removing symbols (duplicate-safe), viewing latest prices,
daily % changes, inline historical sparklines, and one-click navigation
to the Stock Analysis page.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from config import COLORS
from utils.database import add_watchlist_item, get_watchlist, remove_watchlist_item
from utils.market_data import fetch_market_snapshot, get_display_name, infer_currency
from utils.ui import (
    format_currency,
    render_disclaimer,
    render_empty_state,
    render_page_header,
)


def _mini_sparkline(values: list, is_up: bool) -> go.Figure:
    color = COLORS["profit"] if is_up else COLORS["loss"]
    fill = "rgba(0, 200, 150, 0.14)" if is_up else "rgba(255, 77, 109, 0.14)"
    fig = go.Figure(go.Scatter(
        y=values, mode="lines", line=dict(color=color, width=2),
        fill="tozeroy", fillcolor=fill, hoverinfo="skip",
    ))
    fig.update_layout(
        height=64,
        margin=dict(l=0, r=0, t=2, b=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, range=[min(values) * 0.995, max(values) * 1.005] if values else None),
        showlegend=False,
    )
    return fig


def render_watchlist_page(db_path: str, prefer_offline: bool = False) -> None:
    wl_df = get_watchlist(db_path)
    render_page_header(
        "Watchlist",
        "Monitor favorite indices, equities, commodities, and crypto with mini trend charts.",
        badge_text=f"{len(wl_df)} Symbols",
        badge_kind="primary",
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        new_sym = c1.text_input("Add Ticker Symbol", placeholder="e.g. TATAMOTORS.NS, AAPL, MSFT")
        new_name = c2.text_input("Display Name (optional)", placeholder="Auto-filled if left blank")
        c3.write("")
        c3.write("")
        if c3.button("Add to Watchlist", type="primary", use_container_width=True):
            sym_clean = new_sym.strip().upper()
            if not sym_clean:
                st.error("Please enter a ticker symbol.")
            else:
                ok = add_watchlist_item(
                    db_path,
                    symbol=sym_clean,
                    display_name=new_name.strip() or get_display_name(sym_clean),
                    currency=infer_currency(sym_clean),
                    is_demo=0,
                )
                if ok:
                    st.success(f"Added {sym_clean} to watchlist.")
                    st.rerun()
                else:
                    st.warning(f"{sym_clean} is already in your watchlist.")

    if wl_df.empty:
        render_empty_state(
            "Watchlist is empty",
            "Add ticker symbols above (e.g., RELIANCE.NS, TCS.NS, BTC-USD) or load Demo Mode from the sidebar.",
        )
        return

    symbols = wl_df["symbol"].tolist()
    with st.spinner("Loading latest watchlist snapshots..."):
        snap_df, src_label, is_demo, latest_ts = fetch_market_snapshot(symbols, prefer_offline=prefer_offline)

    snap_map = {r["symbol"]: r for _, r in snap_df.iterrows()} if not snap_df.empty else {}
    st.caption(f"Data source: **{src_label}** | Latest available date: **{latest_ts}**")

    # Header row
    h1, h2, h3, h4, h5, h6 = st.columns([1.8, 1.2, 1.1, 1.8, 0.9, 0.8])
    h1.markdown("**Symbol**")
    h2.markdown("**Latest Price**")
    h3.markdown("**Change**")
    h4.markdown("**20-Day Trend**")
    h5.markdown("**Analyze**")
    h6.markdown("**Remove**")
    st.divider()

    for _, item in wl_df.iterrows():
        sym = str(item["symbol"])
        snap = snap_map.get(sym)
        c1, c2, c3, c4, c5, c6 = st.columns([1.8, 1.2, 1.1, 1.8, 0.9, 0.8])

        demo_tag = " `[DEMO]`" if int(item.get("is_demo", 0)) == 1 else ""
        c1.markdown(f"**{sym}**{demo_tag}<br><span style='color:#94A3B8;font-size:0.78rem;'>{item['display_name']}</span>", unsafe_allow_html=True)

        if snap is not None:
            cur = snap["currency"]
            is_up = snap["change_pct"] >= 0
            color = COLORS["profit"] if is_up else COLORS["loss"]
            c2.markdown(f"<span style='font-family:JetBrains Mono,monospace;font-weight:600;'>{format_currency(snap['price'], cur)}</span>", unsafe_allow_html=True)
            c3.markdown(f"<span style='font-family:JetBrains Mono,monospace;color:{color};font-weight:600;'>{snap['change_pct']:+.2f}%</span>", unsafe_allow_html=True)
            with c4:
                if snap["sparkline"] and len(snap["sparkline"]) > 2:
                    st.plotly_chart(_mini_sparkline(snap["sparkline"], is_up), use_container_width=True, config={"displayModeBar": False}, key=f"wl_spark_{sym}")
                else:
                    st.caption("—")
        else:
            c2.caption("Unavailable")
            c3.caption("—")
            c4.caption("No data")

        if c5.button("Open", key=f"wl_open_{sym}", use_container_width=True):
            st.session_state["selected_stock_symbol"] = sym
            st.session_state["current_page"] = "Stock Analysis"
            st.rerun()

        if c6.button("Delete", key=f"wl_del_{sym}", use_container_width=True):
            remove_watchlist_item(db_path, sym)
            st.rerun()

    render_disclaimer("Watchlist prices reflect latest available delayed market data or offline demo CSV when unavailable.")

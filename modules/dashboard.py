"""
Executive Dashboard page for TradingWithOm AI.

All metrics are dynamically computed from actual SQLite records (trades,
holdings, watchlist) and latest available market data. Zero hardcoded fake results.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import COLORS
from modules.trade_review import generate_rule_based_insights
from utils.calculations import calculate_journal_analytics, calculate_portfolio_metrics
from utils.database import get_holdings, get_trades, get_watchlist
from utils.market_data import fetch_market_snapshot, get_price_map
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    format_number,
    render_disclaimer,
    render_empty_state,
    render_insight_card,
    render_kpi_card,
    render_page_header,
)


def render_dashboard_page(db_path: str, prefer_offline: bool = False) -> None:
    trades_df = get_trades(db_path)
    holdings_df = get_holdings(db_path)
    wl_df = get_watchlist(db_path)

    has_demo = (
        (not trades_df.empty and (trades_df["is_demo"] == 1).any())
        or (not holdings_df.empty and (holdings_df["is_demo"] == 1).any())
    )

    render_page_header(
        "TradingWithOm AI Dashboard",
        "Unified snapshot of your portfolio valuation, realized journal performance, watchlist, and key markets.",
        badge_text="Demo Dataset Active" if has_demo else "Live Workspace",
        badge_kind="warning" if has_demo else "profit",
    )

    # Fetch portfolio prices & compute valuation (INR primary display, USD noted separately)
    port_symbols = holdings_df["symbol"].unique().tolist() if not holdings_df.empty else []
    price_map, used_demo_px = get_price_map(port_symbols, prefer_offline=prefer_offline) if port_symbols else ({}, False)
    val_df, totals_by_cur = calculate_portfolio_metrics(holdings_df, price_map)

    inr_tot = totals_by_cur.get("INR", {"invested": 0.0, "market_value": 0.0, "unrealized_pnl": 0.0, "return_pct": 0.0})
    usd_tot = totals_by_cur.get("USD")
    j_stats = calculate_journal_analytics(trades_df)

    # Row 1: Primary Portfolio & Journal KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Investment (INR)",
            format_currency(inr_tot["invested"], "INR"),
            f"+ {format_currency(usd_tot['invested'], 'USD')} USD" if usd_tot else f"{len(holdings_df)} holding(s)",
        )
    with c2:
        render_kpi_card(
            "Current Portfolio Value (INR)",
            format_currency(inr_tot["market_value"], "INR"),
            f"{inr_tot['return_pct']:+.2f}% overall" if inr_tot["invested"] > 0 else "No INR holdings",
            tone="primary",
        )
    with c3:
        render_kpi_card(
            "Unrealized P&L (INR)",
            format_currency(inr_tot["unrealized_pnl"], "INR", True),
            "Demo prices" if used_demo_px else "Latest available price",
            tone="profit" if inr_tot["unrealized_pnl"] >= 0 else "loss",
        )
    with c4:
        render_kpi_card(
            "Realized Journal P&L",
            format_currency(j_stats["net_profit"], "INR", True),
            f"Net after {format_currency(j_stats['total_charges'], 'INR')} charges",
            tone="profit" if j_stats["net_profit"] >= 0 else "loss",
        )

    st.write("")
    # Row 2: Trading Stats KPIs
    pf_str = "∞" if math.isinf(j_stats["profit_factor"]) else format_number(j_stats["profit_factor"], 2)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Total Trades", str(j_stats["total_trades"]), f"{j_stats['winning_trades']}W / {j_stats['losing_trades']}L / {j_stats['breakeven_trades']}BE")
    with s2:
        render_kpi_card("Win Rate", f"{j_stats['win_rate']:.1f}%", f"Avg Win: {format_currency(j_stats['avg_win'], 'INR')}", tone="primary")
    with s3:
        render_kpi_card("Profit Factor", pf_str, f"Expectancy: {format_currency(j_stats['expectancy'], 'INR', True)}", tone="profit" if (math.isinf(j_stats["profit_factor"]) or j_stats["profit_factor"] >= 1.2) else ("loss" if j_stats["total_trades"] > 0 else "default"))
    with s4:
        render_kpi_card("Max Drawdown", format_currency(-j_stats["max_drawdown"], "INR"), f"Best: {format_currency(j_stats['largest_profit'], 'INR')}", tone="loss" if j_stats["max_drawdown"] > 0 else "default")

    st.write("")

    # Row 3: Market Indices Strip
    with st.spinner("Loading key market benchmarks..."):
        idx_syms = ["^NSEI", "^NSEBANK", "^BSESN", "BTC-USD", "GC=F"]
        idx_df, idx_src, idx_demo, idx_ts = fetch_market_snapshot(idx_syms, prefer_offline=prefer_offline)

    if not idx_df.empty:
        st.markdown(f"#### Market Index Performance <span style='font-size:0.78rem;color:#94A3B8;font-weight:400;'>({idx_src} • {idx_ts})</span>", unsafe_allow_html=True)
        mcols = st.columns(len(idx_df))
        for col, (_, row) in zip(mcols, idx_df.iterrows()):
            up = row["change_pct"] >= 0
            clr = COLORS["profit"] if up else COLORS["loss"]
            with col:
                st.markdown(
                    f"""
                    <div class="ticker-card">
                        <div class="ticker-sym">{row['name']}</div>
                        <div class="ticker-price">{format_currency(row['price'], row['currency'])}</div>
                        <div class="ticker-chg" style="color:{clr};">{'▲' if up else '▼'} {row['change_pct']:+.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.write("")
    # Row 4: Equity Curve + Portfolio Allocation Donut
    col_eq, col_alloc = st.columns([1.45, 1])

    with col_eq:
        if trades_df.empty:
            render_empty_state("No equity curve yet", "Record trades in the Trading Journal or enable Demo Mode to plot your equity curve.")
        else:
            eq = trades_df.copy()
            eq["cum_pnl"] = eq["net_pnl"].cumsum()
            eq["trade_num"] = np.arange(1, len(eq) + 1)
            fig_eq = go.Figure(go.Scatter(
                x=eq["trade_num"], y=eq["cum_pnl"], mode="lines+markers",
                line=dict(color=COLORS["profit"] if j_stats["net_profit"] >= 0 else COLORS["loss"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(0, 200, 150, 0.12)" if j_stats["net_profit"] >= 0 else "rgba(255, 77, 109, 0.12)",
                customdata=eq[["trade_date", "instrument", "net_pnl"]].values,
                hovertemplate="Trade #%{x} (%{customdata[0]})<br>%{customdata[1]}: ₹%{customdata[2]:,.2f}<br>Cumulative: ₹%{y:,.2f}<extra></extra>",
            ))
            apply_plotly_theme(fig_eq, height=340, title="Trading Equity Curve (Cumulative Net P&L)")
            fig_eq.update_xaxes(title="Trade #")
            fig_eq.update_yaxes(title="Net P&L (₹)")
            st.plotly_chart(fig_eq, use_container_width=True)

    with col_alloc:
        if val_df.empty:
            render_empty_state("No portfolio holdings", "Add holdings in Portfolio Manager to view asset allocation.")
        else:
            alloc_sub = val_df[val_df["currency"] == "INR"] if "INR" in totals_by_cur else val_df
            cur_lbl = "INR" if "INR" in totals_by_cur else str(alloc_sub["currency"].iloc[0])
            fig_p = go.Figure(go.Pie(
                labels=alloc_sub["symbol"], values=alloc_sub["market_value"], hole=0.58,
                textinfo="label+percent",
                marker=dict(colors=["#3B82F6", "#00C896", "#8B5CF6", "#F59E0B", "#06B6D4", "#FF4D6D"]),
            ))
            apply_plotly_theme(fig_p, height=340, title=f"Portfolio Allocation ({cur_lbl})")
            st.plotly_chart(fig_p, use_container_width=True)

    # Row 5: Recent Trades + Watchlist Overview
    col_tr, col_wl = st.columns([1.45, 1])

    with col_tr:
        st.markdown("#### Recent Trades")
        if trades_df.empty:
            render_empty_state("No recent trades", "Log your first trade on the Trading Journal page.")
        else:
            recent = trades_df.sort_values(by=["trade_date", "id"], ascending=[False, False]).head(7)[
                ["trade_date", "instrument", "direction", "strategy", "net_pnl", "realized_r", "outcome"]
            ].copy()
            recent.columns = ["Date", "Instrument", "Side", "Strategy", "Net P&L (₹)", "R", "Outcome"]
            st.dataframe(recent, use_container_width=True, hide_index=True, height=280)

    with col_wl:
        st.markdown("#### Watchlist Overview")
        if wl_df.empty:
            render_empty_state("Watchlist empty", "Add symbols on the Watchlist page to monitor them here.")
        else:
            wl_syms = wl_df["symbol"].head(6).tolist()
            wl_snap, _, _, _ = fetch_market_snapshot(wl_syms, prefer_offline=prefer_offline)
            if wl_snap.empty:
                st.info("Watchlist prices are currently unavailable.")
            else:
                w_tbl = wl_snap[["symbol", "price", "currency", "change_pct"]].copy()
                w_tbl.columns = ["Symbol", "Price", "Cur", "Chg %"]
                st.dataframe(w_tbl, use_container_width=True, hide_index=True, height=280)

    # Row 6: Performance Insights (Rule-Based)
    st.markdown("#### Performance Insights (Rule-Based)")
    insights = generate_rule_based_insights(trades_df)
    if not insights:
        st.caption("Add more journal trades to generate automated rule-based behavioral insights.")
    else:
        icols = st.columns(2)
        for idx, ins in enumerate(insights[:4]):
            with icols[idx % 2]:
                render_insight_card(f"[{ins['category']}] {ins['title']}", ins["body"], tone=ins["tone"])

    if has_demo:
        render_disclaimer(
            "Demonstration data notice: Records flagged DEMO are synthetic sample data generated with fixed seed 42 for college internship showcase."
        )
    else:
        render_disclaimer("All dashboard metrics are calculated dynamically from your stored SQLite records and delayed market quotes.")

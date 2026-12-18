"""
Journal Analytics page for TradingWithOm AI.

Provides comprehensive performance statistics and 11 interactive Plotly charts:
  - Cumulative P&L & Equity Curve
  - Drawdown Chart
  - Daily P&L
  - Monthly Performance
  - Calendar Heatmap
  - Strategy-wise Performance
  - Emotion-wise Performance
  - Long vs Short Performance
  - Win/Loss Distribution
  - Risk-Reward Distribution
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import COLORS
from utils.calculations import calculate_drawdown_series, calculate_journal_analytics
from utils.database import get_trades
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    format_number,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def render_analytics_page(db_path: str) -> None:
    trades_df = get_trades(db_path)
    demo_count = int((trades_df["is_demo"] == 1).sum()) if not trades_df.empty else 0

    render_page_header(
        "Journal Analytics",
        "Deep statistical breakdown of edge, drawdowns, execution psychology, and strategy performance.",
        badge_text="Includes Demo Data" if demo_count > 0 else "Actual Records",
        badge_kind="warning" if demo_count > 0 else "profit",
    )

    if trades_df.empty:
        render_empty_state(
            "Not enough trades for analytics",
            "Add trades in the Trading Journal or enable Demo Mode in the sidebar to inspect performance charts and statistics.",
        )
        return

    stats = calculate_journal_analytics(trades_df)
    pf_str = "∞" if math.isinf(stats["profit_factor"]) else format_number(stats["profit_factor"], 2)

    # Row 1: Core KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Net Profit", format_currency(stats["net_profit"], "INR", True), f"Charges: {format_currency(stats['total_charges'], 'INR')}", tone="profit" if stats["net_profit"] >= 0 else "loss")
    with c2:
        render_kpi_card("Win Rate", f"{stats['win_rate']:.1f}%", f"{stats['winning_trades']}W / {stats['losing_trades']}L / {stats['breakeven_trades']}BE", tone="primary")
    with c3:
        render_kpi_card("Profit Factor", pf_str, f"GP/GL ratio", tone="profit" if (math.isinf(stats["profit_factor"]) or stats["profit_factor"] >= 1.2) else "loss")
    with c4:
        render_kpi_card("Expectancy / Trade", format_currency(stats["expectancy"], "INR", True), f"Avg R: {stats['avg_realized_r']:+.2f}R", tone="profit" if stats["expectancy"] >= 0 else "loss")
    with c5:
        render_kpi_card("Max Drawdown", format_currency(-stats["max_drawdown"], "INR"), f"Loss rate: {stats['loss_rate']:.1f}%", tone="loss")

    st.write("")
    # Row 2: Secondary KPIs
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        render_kpi_card("Total Trades", str(stats["total_trades"]), "Completed")
    with s2:
        render_kpi_card("Avg Win", format_currency(stats["avg_win"], "INR"), f"Largest: {format_currency(stats['largest_profit'], 'INR')}", tone="profit")
    with s3:
        render_kpi_card("Avg Loss", format_currency(-stats["avg_loss"], "INR"), f"Largest: {format_currency(stats['largest_loss'], 'INR')}", tone="loss")
    with s4:
        render_kpi_card("Gross Profit", format_currency(stats["gross_profit"], "INR"), "Winning trades", tone="profit")
    with s5:
        render_kpi_card("Gross Loss", format_currency(-stats["gross_loss"], "INR"), "Losing trades", tone="loss")
    with s6:
        render_kpi_card("Max Streaks", f"{stats['max_win_streak']}W / {stats['max_loss_streak']}L", f"Avg Plan R:R 1:{stats['avg_planned_rr']:.2f}", tone="primary")

    st.write("")
    df = trades_df.copy()
    df["cum_pnl"] = df["net_pnl"].cumsum()
    df["drawdown"] = calculate_drawdown_series(df["cum_pnl"])
    df["trade_num"] = np.arange(1, len(df) + 1)
    df["month"] = df["trade_date_dt"].dt.strftime("%Y-%m")

    # Optional starting capital input for percentage equity curve
    with st.expander("Equity Curve Reference Capital", expanded=False):
        ref_cap = st.number_input("Starting Capital (₹) for Equity Curve", min_value=1000.0, value=100000.0, step=10000.0)
    df["equity"] = ref_cap + df["cum_pnl"]

    # Charts Tabbed cleanly
    t_eq, t_time, t_break, t_dist = st.tabs([
        "Equity & Drawdown", "Daily / Monthly / Heatmap", "Strategy, Emotion & Side", "Distributions"
    ])

    with t_eq:
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=df["trade_num"], y=df["cum_pnl"], mode="lines+markers",
            name="Cumulative P&L",
            line=dict(color=COLORS["profit"] if stats["net_profit"] >= 0 else COLORS["loss"], width=2.4),
            fill="tozeroy",
            fillcolor="rgba(0, 200, 150, 0.12)" if stats["net_profit"] >= 0 else "rgba(255, 77, 109, 0.12)",
            customdata=df[["trade_date", "instrument", "net_pnl"]].values,
            hovertemplate="Trade #%{x}<br>%{customdata[0]} — %{customdata[1]}<br>Trade P&L: ₹%{customdata[2]:,.2f}<br>Cumulative: ₹%{y:,.2f}<extra></extra>",
        ))
        apply_plotly_theme(fig_cum, height=340, title="Cumulative Net P&L")
        fig_cum.update_xaxes(title="Trade Sequence #")
        fig_cum.update_yaxes(title="Cumulative P&L (₹)")
        st.plotly_chart(fig_cum, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=df["trade_date_dt"], y=df["equity"], mode="lines",
                name="Account Equity", line=dict(color=COLORS["primary"], width=2.2),
            ))
            apply_plotly_theme(fig_eq, height=310, title=f"Equity Curve (Base ₹{ref_cap:,.0f})")
            fig_eq.update_yaxes(title="Equity (₹)")
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_b:
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=df["trade_num"], y=df["drawdown"], mode="lines",
                name="Drawdown", line=dict(color=COLORS["loss"], width=2),
                fill="tozeroy", fillcolor="rgba(255, 77, 109, 0.18)",
            ))
            apply_plotly_theme(fig_dd, height=310, title="Drawdown Curve (from Peak P&L)")
            fig_dd.update_xaxes(title="Trade Sequence #")
            fig_dd.update_yaxes(title="Drawdown (₹)")
            st.plotly_chart(fig_dd, use_container_width=True)

    with t_time:
        daily = df.groupby("trade_date", as_index=False)["net_pnl"].sum().sort_values("trade_date")
        daily["color"] = np.where(daily["net_pnl"] >= 0, COLORS["profit"], COLORS["loss"])
        fig_d = go.Figure(go.Bar(x=daily["trade_date"], y=daily["net_pnl"], marker_color=daily["color"], name="Daily P&L"))
        apply_plotly_theme(fig_d, height=310, title="Daily Net P&L")
        st.plotly_chart(fig_d, use_container_width=True)

        col_m, col_h = st.columns(2)
        with col_m:
            monthly = df.groupby("month", as_index=False).agg(net_pnl=("net_pnl", "sum"), trades=("id", "count"))
            monthly["color"] = np.where(monthly["net_pnl"] >= 0, COLORS["profit"], COLORS["loss"])
            fig_m = go.Figure(go.Bar(
                x=monthly["month"], y=monthly["net_pnl"], marker_color=monthly["color"],
                text=monthly["net_pnl"].apply(lambda v: f"₹{v:,.0f}"), textposition="outside",
            ))
            apply_plotly_theme(fig_m, height=320, title="Monthly Performance")
            st.plotly_chart(fig_m, use_container_width=True)

        with col_h:
            # Calendar-style Weekday x Week-of-Month P&L Heatmap
            cal = df.dropna(subset=["trade_date_dt"]).copy()
            cal["weekday"] = cal["trade_date_dt"].dt.day_name().str[:3]
            cal["week"] = cal["trade_date_dt"].dt.strftime("%Y-W%U")
            day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            present_days = [d for d in day_order if d in cal["weekday"].values]
            piv = cal.pivot_table(index="weekday", columns="week", values="net_pnl", aggfunc="sum", fill_value=0.0)
            piv = piv.reindex(present_days)
            fig_hm = go.Figure(go.Heatmap(
                z=piv.values, x=piv.columns.tolist(), y=piv.index.tolist(),
                colorscale=[[0.0, COLORS["loss"]], [0.5, "#1E293B"], [1.0, COLORS["profit"]]],
                zmid=0, colorbar=dict(title="P&L (₹)"),
            ))
            apply_plotly_theme(fig_hm, height=320, title="Calendar P&L Heatmap (Weekday × Week)")
            st.plotly_chart(fig_hm, use_container_width=True)

    with t_break:
        strat_grp = df.groupby("strategy", as_index=False).agg(
            trades=("id", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=("outcome", lambda s: (s == "Win").mean() * 100.0),
        ).sort_values("net_pnl", ascending=False)

        emo_grp = df.groupby("emotion", as_index=False).agg(
            trades=("id", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=("outcome", lambda s: (s == "Win").mean() * 100.0),
        ).sort_values("net_pnl", ascending=False)

        side_grp = df.groupby("direction", as_index=False).agg(
            trades=("id", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=("outcome", lambda s: (s == "Win").mean() * 100.0),
        )

        c_s, c_e = st.columns(2)
        with c_s:
            fig_s = go.Figure(go.Bar(
                y=strat_grp["strategy"], x=strat_grp["net_pnl"], orientation="h",
                marker_color=np.where(strat_grp["net_pnl"] >= 0, COLORS["profit"], COLORS["loss"]),
                text=strat_grp["win_rate"].apply(lambda w: f"{w:.0f}% WR"), textposition="auto",
            ))
            apply_plotly_theme(fig_s, height=340, title="Strategy-wise Net P&L & Win Rate")
            fig_s.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_s, use_container_width=True)

        with c_e:
            fig_e = go.Figure(go.Bar(
                y=emo_grp["emotion"], x=emo_grp["net_pnl"], orientation="h",
                marker_color=np.where(emo_grp["net_pnl"] >= 0, COLORS["profit"], COLORS["loss"]),
                text=emo_grp["trades"].apply(lambda n: f"{n} trades"), textposition="auto",
            ))
            apply_plotly_theme(fig_e, height=340, title="Emotion-wise Net P&L")
            fig_e.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_e, use_container_width=True)

        col_ls, col_tbl = st.columns([1, 1.4])
        with col_ls:
            fig_ls = go.Figure(go.Bar(
                x=side_grp["direction"], y=side_grp["net_pnl"],
                marker_color=np.where(side_grp["net_pnl"] >= 0, COLORS["profit"], COLORS["loss"]),
                text=side_grp["win_rate"].apply(lambda w: f"{w:.1f}% WR"), textposition="outside",
            ))
            apply_plotly_theme(fig_ls, height=300, title="Long vs Short Net P&L")
            st.plotly_chart(fig_ls, use_container_width=True)
        with col_tbl:
            st.markdown("##### Strategy Breakdown Table")
            tbl = strat_grp.copy()
            tbl["net_pnl"] = tbl["net_pnl"].round(2)
            tbl["win_rate"] = tbl["win_rate"].round(1)
            tbl.columns = ["Strategy", "Trades", "Net P&L (₹)", "Win Rate (%)"]
            st.dataframe(tbl, use_container_width=True, hide_index=True, height=260)

    with t_dist:
        col_wl, col_rr = st.columns(2)
        with col_wl:
            oc = df["outcome"].value_counts().reset_index()
            oc.columns = ["Outcome", "Count"]
            cmap = {"Win": COLORS["profit"], "Loss": COLORS["loss"], "Breakeven": COLORS["text_secondary"]}
            fig_wl = go.Figure(go.Pie(
                labels=oc["Outcome"], values=oc["Count"], hole=0.58,
                marker=dict(colors=[cmap.get(x, COLORS["primary"]) for x in oc["Outcome"]]),
            ))
            apply_plotly_theme(fig_wl, height=330, title="Win / Loss / Breakeven Distribution")
            st.plotly_chart(fig_wl, use_container_width=True)

        with col_rr:
            r_vals = df.loc[df["risk_amount"] > 0, "realized_r"]
            if r_vals.empty:
                render_empty_state("No Stop-Loss Data", "Record stop-loss levels on your trades to analyze realized R-multiple distribution.")
            else:
                fig_rr = px.histogram(
                    r_vals, nbins=18, labels={"value": "Realized R Multiple"},
                    color_discrete_sequence=[COLORS["primary"]],
                )
                fig_rr.add_vline(x=0, line_dash="dash", line_color=COLORS["warning"])
                apply_plotly_theme(fig_rr, height=330, title="Realized R-Multiple Distribution")
                st.plotly_chart(fig_rr, use_container_width=True)

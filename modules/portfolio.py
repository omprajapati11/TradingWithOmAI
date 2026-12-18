"""
Portfolio Manager page for TradingWithOm AI.

Full CRUD for stock/asset holdings with live/offline valuation,
allocation donut charts, and strict currency separation (INR vs USD).
"""

from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import COLORS
from utils.calculations import calculate_portfolio_metrics
from utils.database import add_holding, delete_holding, get_holdings, update_holding
from utils.market_data import get_price_map, infer_currency
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def render_portfolio_page(db_path: str, prefer_offline: bool = False) -> None:
    holdings_df = get_holdings(db_path)
    demo_count = int((holdings_df["is_demo"] == 1).sum()) if not holdings_df.empty else 0

    render_page_header(
        "Portfolio Manager",
        "Track equity holdings, unrealized P&L, return percentages, and allocation by currency.",
        badge_text=f"{demo_count} Demo Holdings" if demo_count > 0 else "Portfolio Tracker",
        badge_kind="warning" if demo_count > 0 else "primary",
    )

    tab_view, tab_add, tab_manage = st.tabs(["Overview & Allocation", "Add Holding", "Edit / Remove"])

    with tab_view:
        if holdings_df.empty:
            render_empty_state(
                "Your portfolio is empty",
                "Add holdings in the 'Add Holding' tab or turn on Demo Mode in the sidebar to inspect a sample portfolio.",
            )
        else:
            symbols = holdings_df["symbol"].unique().tolist()
            with st.spinner("Fetching latest available prices for portfolio holdings..."):
                price_map, used_demo_px = get_price_map(symbols, prefer_offline=prefer_offline)

            val_df, totals_by_cur = calculate_portfolio_metrics(holdings_df, price_map)

            if used_demo_px:
                st.info("Some or all market prices are loaded from the offline demonstration CSV dataset.")

            # Display separate summary sections for each currency (never mix INR and USD)
            for cur, totals in totals_by_cur.items():
                st.markdown(f"#### {cur} Portfolio Summary")
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    render_kpi_card("Total Invested", format_currency(totals["invested"], cur), f"{totals['holdings_count']} holding(s)")
                with k2:
                    render_kpi_card("Current Value", format_currency(totals["market_value"], cur), "Latest available price", tone="primary")
                with k3:
                    render_kpi_card(
                        "Unrealized P&L",
                        format_currency(totals["unrealized_pnl"], cur, show_sign=True),
                        f"{totals['return_pct']:+.2f}% return",
                        tone="profit" if totals["unrealized_pnl"] >= 0 else "loss",
                    )
                with k4:
                    render_kpi_card(
                        "Return %",
                        f"{totals['return_pct']:+.2f}%",
                        "Cost vs market value",
                        tone="profit" if totals["return_pct"] >= 0 else "loss",
                    )

                st.write("")
                sub = val_df[val_df["currency"] == cur].copy()
                c_donut, c_bar = st.columns([1, 1.2])
                with c_donut:
                    fig_d = go.Figure(go.Pie(
                        labels=sub["symbol"], values=sub["market_value"], hole=0.58,
                        textinfo="label+percent",
                        marker=dict(colors=["#3B82F6", "#00C896", "#8B5CF6", "#F59E0B", "#06B6D4", "#FF4D6D", "#10B981"]),
                    ))
                    apply_plotly_theme(fig_d, height=320, title=f"Allocation ({cur})")
                    st.plotly_chart(fig_d, use_container_width=True)

                with c_bar:
                    bar_colors = [COLORS["profit"] if v >= 0 else COLORS["loss"] for v in sub["unrealized_pnl"]]
                    fig_b = go.Figure(go.Bar(
                        x=sub["symbol"], y=sub["return_pct"], marker_color=bar_colors,
                        text=sub["return_pct"].apply(lambda p: f"{p:+.1f}%"), textposition="outside",
                    ))
                    apply_plotly_theme(fig_b, height=320, title=f"Holding Return % ({cur})")
                    fig_b.update_yaxes(title="Return (%)")
                    st.plotly_chart(fig_b, use_container_width=True)

                tbl = sub[[
                    "symbol", "purchase_date", "quantity", "avg_buy_price",
                    "current_price", "invested", "market_value", "unrealized_pnl",
                    "return_pct", "allocation_pct", "price_available", "is_demo",
                ]].copy()
                tbl["price_available"] = tbl["price_available"].map({True: "Market", False: "Fallback (Cost)"})
                tbl["is_demo"] = tbl["is_demo"].map({1: "DEMO", 0: "User"})
                tbl.columns = [
                    "Symbol", "Buy Date", "Qty", f"Avg Buy ({cur})", f"Latest ({cur})",
                    f"Invested ({cur})", f"Value ({cur})", f"Unreal. P&L ({cur})",
                    "Return %", "Alloc %", "Price Src", "Tag",
                ]
                st.dataframe(tbl, use_container_width=True, hide_index=True)

    with tab_add:
        with st.form("add_holding_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            h_sym = c1.text_input("Stock Symbol", placeholder="e.g. RELIANCE.NS, TCS.NS, AAPL, BTC-USD")
            h_date = c2.date_input("Purchase Date", value=date.today())
            c3, c4, c5 = st.columns(3)
            h_price = c3.number_input("Average Buy Price", min_value=0.01, value=100.0, step=1.0, format="%.2f")
            h_qty = c4.number_input("Quantity", min_value=0.0001, value=10.0, step=1.0, format="%.2f")
            h_cur = c5.selectbox("Currency", ["Auto-detect", "INR", "USD"])
            if st.form_submit_button("Add Holding", type="primary"):
                if not h_sym.strip():
                    st.error("Stock symbol is required.")
                else:
                    cur = infer_currency(h_sym) if h_cur == "Auto-detect" else h_cur
                    add_holding(db_path, h_sym, h_date.strftime("%Y-%m-%d"), h_price, h_qty, cur, is_demo=0)
                    st.success(f"Added {h_qty} units of {h_sym.strip().upper()} ({cur}).")
                    st.rerun()

    with tab_manage:
        if holdings_df.empty:
            render_empty_state("No holdings to manage", "Add a holding first to edit or remove it.")
        else:
            id_list = holdings_df["id"].tolist()
            label_map = {
                int(r["id"]): f"#{int(r['id'])} | {r['symbol']} — {r['quantity']} units @ {format_currency(r['avg_buy_price'], r['currency'])}"
                for _, r in holdings_df.iterrows()
            }
            sel_id = st.selectbox("Select Holding", id_list, format_func=lambda x: label_map[int(x)])
            row = holdings_df[holdings_df["id"] == sel_id].iloc[0]

            with st.form("edit_holding_form"):
                c1, c2 = st.columns(2)
                e_sym = c1.text_input("Symbol", value=str(row["symbol"]))
                e_dt = c2.date_input("Purchase Date", value=pd.to_datetime(row["purchase_date"]).date())
                c3, c4, c5 = st.columns(3)
                e_px = c3.number_input("Avg Buy Price", min_value=0.01, value=float(row["avg_buy_price"]), format="%.2f")
                e_qty = c4.number_input("Quantity", min_value=0.0001, value=float(row["quantity"]), format="%.2f")
                e_cur = c5.selectbox("Currency", ["INR", "USD"], index=0 if row["currency"] == "INR" else 1)

                b1, b2 = st.columns(2)
                if b1.form_submit_button("Update Holding", type="primary"):
                    update_holding(db_path, int(sel_id), e_sym, e_dt.strftime("%Y-%m-%d"), e_px, e_qty, e_cur)
                    st.success(f"Updated holding #{sel_id}.")
                    st.rerun()
                if b2.form_submit_button("Remove Holding"):
                    delete_holding(db_path, int(sel_id))
                    st.warning(f"Removed holding #{sel_id}.")
                    st.rerun()

    render_disclaimer(
        "Currency separation: INR and USD holdings are displayed in separate sections because no live FX conversion feed is configured. "
        "Market prices reflect the latest available delayed close."
    )

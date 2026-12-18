"""
Reports & Exports page for TradingWithOm AI.

Provides date-filtered CSV downloads for:
  - Trading Journal
  - Portfolio Holdings
  - Monthly Performance Summary
  - Strategy Analysis Summary
  - Strategy Backtesting Results (from latest session run)
  - Machine Learning Evaluation Report (from latest session run)
"""

from __future__ import annotations

import json
from datetime import date
import pandas as pd
import streamlit as st

from utils.calculations import calculate_journal_analytics, calculate_portfolio_metrics
from utils.database import get_holdings, get_trades
from utils.market_data import get_price_map
from utils.ui import render_page_header


def render_reports_page(db_path: str, prefer_offline: bool = False) -> None:
    render_page_header(
        "Reports & Exports",
        "Generate and download clean CSV and text reports for internship submission, review, or backup.",
        badge_text="Export Center",
        badge_kind="primary",
    )

    trades_df = get_trades(db_path)
    holdings_df = get_holdings(db_path)

    # Global date filter for trade-based reports
    with st.container(border=True):
        st.markdown("##### Date Filter for Trade-Based Reports")
        if not trades_df.empty and trades_df["trade_date_dt"].notna().any():
            min_d = trades_df["trade_date_dt"].min().date()
            max_d = trades_df["trade_date_dt"].max().date()
            dt_range = st.date_input("Select Date Range", value=(min_d, max_d), key="rep_dt")
            if isinstance(dt_range, (tuple, list)) and len(dt_range) == 2:
                s_dt, e_dt = pd.Timestamp(dt_range[0]), pd.Timestamp(dt_range[1])
                filtered_trades = trades_df[(trades_df["trade_date_dt"] >= s_dt) & (trades_df["trade_date_dt"] <= e_dt)].copy()
            else:
                filtered_trades = trades_df.copy()
        else:
            filtered_trades = trades_df.copy()
            st.caption("No trades recorded yet — trade-based exports will activate once trades exist.")

    st.write("")
    c1, c2 = st.columns(2)

    # 1. Trading Journal CSV
    with c1:
        with st.container(border=True):
            st.markdown("##### 1. Trading Journal CSV")
            st.caption(f"{len(filtered_trades)} trade(s) in selected range with calculated P&L and R-multiples.")
            if not filtered_trades.empty:
                exp = filtered_trades.drop(columns=["trade_date_dt"], errors="ignore")
                st.download_button(
                    "Download Journal CSV",
                    data=exp.to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_journal_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("No Trades Available", disabled=True, use_container_width=True, key="dis_j")

    # 2. Portfolio CSV
    with c2:
        with st.container(border=True):
            st.markdown("##### 2. Portfolio Holdings CSV")
            st.caption(f"{len(holdings_df)} holding(s) with latest available valuation and unrealized P&L.")
            if not holdings_df.empty:
                price_map, _ = get_price_map(holdings_df["symbol"].unique().tolist(), prefer_offline=prefer_offline)
                val_df, _ = calculate_portfolio_metrics(holdings_df, price_map)
                st.download_button(
                    "Download Portfolio CSV",
                    data=val_df.to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_portfolio_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("No Holdings Available", disabled=True, use_container_width=True, key="dis_p")

    c3, c4 = st.columns(2)

    # 3. Monthly Performance CSV
    with c3:
        with st.container(border=True):
            st.markdown("##### 3. Monthly Performance CSV")
            st.caption("Monthly trade count, win rate, gross profit/loss, charges, and net P&L.")
            if not filtered_trades.empty:
                tmp = filtered_trades.copy()
                tmp["month"] = tmp["trade_date_dt"].dt.strftime("%Y-%m")
                monthly = tmp.groupby("month", as_index=False).agg(
                    trades=("id", "count"),
                    wins=("outcome", lambda s: int((s == "Win").sum())),
                    losses=("outcome", lambda s: int((s == "Loss").sum())),
                    win_rate_pct=("outcome", lambda s: round(float((s == "Win").mean() * 100.0), 2)),
                    charges=("charges", lambda s: round(float(s.sum()), 2)),
                    net_pnl=("net_pnl", lambda s: round(float(s.sum()), 2)),
                )
                st.download_button(
                    "Download Monthly Performance CSV",
                    data=monthly.to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_monthly_performance.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("No Data Available", disabled=True, use_container_width=True, key="dis_m")

    # 4. Strategy Analysis CSV
    with c4:
        with st.container(border=True):
            st.markdown("##### 4. Strategy Analysis CSV")
            st.caption("Performance breakdown by trading strategy with win rate, avg R, and net P&L.")
            if not filtered_trades.empty:
                strat = filtered_trades.groupby("strategy", as_index=False).agg(
                    trades=("id", "count"),
                    wins=("outcome", lambda s: int((s == "Win").sum())),
                    losses=("outcome", lambda s: int((s == "Loss").sum())),
                    win_rate_pct=("outcome", lambda s: round(float((s == "Win").mean() * 100.0), 2)),
                    avg_realized_r=("realized_r", lambda s: round(float(s.mean()), 2)),
                    net_pnl=("net_pnl", lambda s: round(float(s.sum()), 2)),
                ).sort_values("net_pnl", ascending=False)
                st.download_button(
                    "Download Strategy Analysis CSV",
                    data=strat.to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_strategy_analysis.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("No Data Available", disabled=True, use_container_width=True, key="dis_s")

    c5, c6 = st.columns(2)

    # 5. Backtesting Results CSV
    with c5:
        with st.container(border=True):
            st.markdown("##### 5. Backtesting Results CSV")
            bt_payload = st.session_state.get("last_backtest")
            if bt_payload and bt_payload["bt"].get("ok"):
                bt = bt_payload["bt"]
                st.caption(f"Latest run: {bt_payload['symbol']} — {bt['strategy']} ({bt['num_trades']} trades).")
                bt_trades = bt["trades"] if not bt["trades"].empty else pd.DataFrame([{"note": "No trades triggered"}])
                st.download_button(
                    "Download Backtest Trades CSV",
                    data=bt_trades.to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_backtest_trades.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                st.download_button(
                    "Download Backtest Equity Curve CSV",
                    data=bt["equity_curve"].to_csv(index=False).encode("utf-8"),
                    file_name="tradingwithom_backtest_equity.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.caption("Run a strategy backtest on the 'Strategy Backtesting' page first to export results.")
                st.button("No Backtest Run Yet", disabled=True, use_container_width=True, key="dis_bt")

    # 6. ML Evaluation Report
    with c6:
        with st.container(border=True):
            st.markdown("##### 6. ML Evaluation Report")
            ml_payload = st.session_state.get("ml_last_result")
            if ml_payload and ml_payload["ml"].get("ok"):
                ml = ml_payload["ml"]
                st.caption(f"Latest model: {ml_payload['symbol']} ({ml_payload['period']}, {ml['total_samples']} samples).")
                lines = [
                    "TradingWithOm AI - Machine Learning Evaluation Report",
                    f"Generated: {date.today().isoformat()}",
                    f"Symbol: {ml_payload['symbol']}",
                    f"Period: {ml_payload['period']}",
                    f"Data Source: {ml_payload['source']}",
                    f"Training Range: {ml['train_start']} to {ml['train_end']} ({ml['train_count']} rows)",
                    f"Testing Range: {ml['test_start']} to {ml['test_end']} ({ml['test_count']} rows)",
                    f"Inference Candle: {ml['inference_date']}",
                    "",
                    "Model Metrics (Chronological Hold-Out Test Set):",
                ]
                for m_name, m_info in ml["models"].items():
                    lines.append(
                        f"- {m_name}: Accuracy={m_info['accuracy']:.2f}%, "
                        f"WalkFwd={m_info['wf_accuracy']:.2f}%, "
                        f"Precision={m_info['precision']:.2f}%, "
                        f"Recall={m_info['recall']:.2f}%, "
                        f"F1={m_info['f1']:.2f}%, "
                        f"UpProb={m_info['prob_up']:.2f}%"
                    )
                lines.append("")
                lines.append("Disclaimer: Statistical probabilities only; not financial advice or guaranteed performance.")
                report_txt = "\n".join(lines)
                st.download_button(
                    "Download ML Report (.txt)",
                    data=report_txt.encode("utf-8"),
                    file_name="tradingwithom_ml_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            else:
                st.caption("Train a model on the 'AI Prediction' page first to export the evaluation report.")
                st.button("No ML Evaluation Yet", disabled=True, use_container_width=True, key="dis_ml")

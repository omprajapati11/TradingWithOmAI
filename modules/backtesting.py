"""
Strategy Backtesting page for TradingWithOm AI.

Supports:
  - EMA 9 and EMA 21 Crossover
  - RSI Mean Reversion
  - Moving Average Crossover (SMA)

Strictly avoids look-ahead bias (signals at close[t], execute at open[t+1])
and accounts for transaction costs and slippage.
"""

from __future__ import annotations

import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import COLORS, MARKET_INSTRUMENTS, PERIOD_OPTIONS
from utils.backtest_engine import run_backtest
from utils.indicators import compute_ema, compute_sma
from utils.market_data import fetch_stock_history, infer_currency
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    format_number,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


STRATEGIES = [
    "EMA 9 and EMA 21 Crossover",
    "RSI Mean Reversion",
    "Moving Average Crossover",
]


def render_backtesting_page(prefer_offline: bool = False) -> None:
    render_page_header(
        "Strategy Backtesting",
        "Simulate rule-based strategies with next-bar-open execution, transaction costs, and slippage.",
        badge_text="No Look-Ahead Bias",
        badge_kind="profit",
    )

    known_symbols = [item["symbol"] for item in MARKET_INSTRUMENTS]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.1, 1.3])
        preset = c1.selectbox("Stock Symbol", known_symbols, index=3, key="bt_sym")
        custom_sym = c2.text_input("Or Custom Symbol", placeholder="e.g. TCS.NS, BTC-USD", key="bt_custom")
        period_lbl = c3.selectbox("Historical Period", ["6 Months", "1 Year", "2 Years", "5 Years"], index=2, key="bt_period")
        strategy = c4.selectbox("Strategy", STRATEGIES, key="bt_strat")

        s1, s2, s3 = st.columns(3)
        initial_cap = s1.number_input("Initial Capital", min_value=1000.0, value=100000.0, step=10000.0)
        commission_pct = s2.number_input("Transaction Cost (% per side)", min_value=0.0, max_value=2.0, value=0.05, step=0.01, format="%.2f")
        slippage_pct = s3.number_input("Slippage (% per side)", min_value=0.0, max_value=2.0, value=0.05, step=0.01, format="%.2f")

        params = {}
        p1, p2, p3, p4 = st.columns(4)
        if strategy == "EMA 9 and EMA 21 Crossover":
            fast_p = p1.number_input("Fast EMA", min_value=3, max_value=50, value=9, step=1)
            slow_p = p2.number_input("Slow EMA", min_value=10, max_value=200, value=21, step=1)
            params = {"fast_period": int(fast_p), "slow_period": int(slow_p)}
        elif strategy == "Moving Average Crossover":
            fast_p = p1.number_input("Fast SMA", min_value=5, max_value=100, value=20, step=1)
            slow_p = p2.number_input("Slow SMA", min_value=15, max_value=250, value=50, step=1)
            params = {"fast_period": int(fast_p), "slow_period": int(slow_p)}
        else:
            rsi_p = p1.number_input("RSI Period", min_value=5, max_value=30, value=14, step=1)
            oversold = p2.number_input("Oversold Entry (<)", min_value=10, max_value=45, value=30, step=1)
            overbought = p3.number_input("Overbought Exit (>)", min_value=55, max_value=90, value=70, step=1)
            params = {"rsi_period": int(rsi_p), "oversold": float(oversold), "overbought": float(overbought)}

        run_btn = p4.button("Run Backtest", type="primary", use_container_width=True)

    symbol = custom_sym.strip().upper() if custom_sym.strip() else preset
    currency = infer_currency(symbol)

    if run_btn:
        if "fast_period" in params and params["fast_period"] >= params["slow_period"]:
            st.error("Fast period must be strictly smaller than Slow period.")
            return
        with st.spinner(f"Running {strategy} backtest on {symbol}..."):
            res = fetch_stock_history(symbol, period=PERIOD_OPTIONS[period_lbl], prefer_offline=prefer_offline)
            if res["data"] is None or res["data"].empty:
                st.error(res["error"] or "Market data unavailable.")
                return
            bt = run_backtest(
                res["data"],
                strategy=strategy,
                initial_capital=initial_cap,
                commission_pct=commission_pct,
                slippage_pct=slippage_pct,
                params=params,
            )
            st.session_state["last_backtest"] = {
                "symbol": symbol,
                "currency": currency,
                "source": res["source"],
                "is_demo": res["is_demo"],
                "ohlcv": res["data"],
                "bt": bt,
                "params": params,
            }

    if "last_backtest" not in st.session_state:
        render_empty_state(
            "Ready to backtest",
            "Choose a symbol, strategy, capital, costs, and parameters above, then click 'Run Backtest'.",
        )
        return

    payload = st.session_state["last_backtest"]
    bt = payload["bt"]
    if not bt.get("ok"):
        st.error(bt.get("error", "Backtest failed."))
        return

    cur = payload["currency"]
    st.caption(
        f"**{payload['symbol']}** | **{bt['strategy']}** | {bt['start_date']} → {bt['end_date']} | "
        f"Source: **{payload['source']}**"
    )
    if payload["is_demo"]:
        st.warning("Backtest executed on offline demonstration CSV data (synthetic prices).")

    pf_txt = "∞" if math.isinf(bt["profit_factor"]) else format_number(bt["profit_factor"], 2)
    alpha = bt["total_return_pct"] - bt["buyhold_return_pct"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Final Portfolio Value", format_currency(bt["final_value"], cur), f"Initial: {format_currency(bt['initial_capital'], cur)}", tone="profit" if bt["total_return_pct"] >= 0 else "loss")
    with k2:
        render_kpi_card("Strategy Return", f"{bt['total_return_pct']:+.2f}%", f"vs B&H: {bt['buyhold_return_pct']:+.2f}% ({alpha:+.2f}%)", tone="profit" if bt["total_return_pct"] >= 0 else "loss")
    with k3:
        render_kpi_card("Win Rate", f"{bt['win_rate']:.1f}%", f"{bt['num_trades']} trade(s)", tone="primary")
    with k4:
        render_kpi_card("Profit Factor", pf_txt, "Gross Profit / Loss", tone="profit" if (math.isinf(bt["profit_factor"]) or bt["profit_factor"] >= 1.2) else "warning")
    with k5:
        render_kpi_card("Max Drawdown", f"-{bt['max_drawdown_pct']:.2f}%", "Peak-to-trough", tone="loss")

    st.write("")
    eq = bt["equity_curve"]
    trades_df = bt["trades"]

    # Equity curve vs Buy & Hold
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(
        x=eq["Date"], y=eq["Strategy_Equity"], name="Strategy Equity",
        line=dict(color=COLORS["profit"], width=2.4),
    ))
    fig_eq.add_trace(go.Scatter(
        x=eq["Date"], y=eq["BuyHold_Equity"], name="Buy & Hold Benchmark",
        line=dict(color=COLORS["text_secondary"], width=1.8, dash="dash"),
    ))
    apply_plotly_theme(fig_eq, height=340, title="Equity Curve: Strategy vs Buy & Hold")
    fig_eq.update_yaxes(title=f"Portfolio Value ({cur})")
    st.plotly_chart(fig_eq, use_container_width=True)

    # Price Chart with Entry/Exit markers
    ohlcv = payload["ohlcv"]
    fig_px = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05)
    fig_px.add_trace(go.Scatter(x=ohlcv.index, y=ohlcv["Close"], name="Close Price", line=dict(color="#60A5FA", width=1.8)), row=1, col=1)

    if bt["strategy"] == "EMA 9 and EMA 21 Crossover":
        fig_px.add_trace(go.Scatter(x=ohlcv.index, y=compute_ema(ohlcv["Close"], payload["params"]["fast_period"]), name="Fast EMA", line=dict(color="#F59E0B", width=1.2)), row=1, col=1)
        fig_px.add_trace(go.Scatter(x=ohlcv.index, y=compute_ema(ohlcv["Close"], payload["params"]["slow_period"]), name="Slow EMA", line=dict(color="#A78BFA", width=1.2)), row=1, col=1)
    elif bt["strategy"] == "Moving Average Crossover":
        fig_px.add_trace(go.Scatter(x=ohlcv.index, y=compute_sma(ohlcv["Close"], payload["params"]["fast_period"]), name="Fast SMA", line=dict(color="#F59E0B", width=1.2)), row=1, col=1)
        fig_px.add_trace(go.Scatter(x=ohlcv.index, y=compute_sma(ohlcv["Close"], payload["params"]["slow_period"]), name="Slow SMA", line=dict(color="#A78BFA", width=1.2)), row=1, col=1)

    if not trades_df.empty:
        fig_px.add_trace(go.Scatter(
            x=trades_df["entry_date"], y=trades_df["entry_price"],
            mode="markers", name="Entry (Buy)",
            marker=dict(symbol="triangle-up", size=11, color=COLORS["profit"], line=dict(width=1, color="#080D18")),
        ), row=1, col=1)
        fig_px.add_trace(go.Scatter(
            x=trades_df["exit_date"], y=trades_df["exit_price"],
            mode="markers", name="Exit (Sell)",
            marker=dict(symbol="triangle-down", size=11, color=COLORS["loss"], line=dict(width=1, color="#080D18")),
        ), row=1, col=1)

    fig_px.add_trace(go.Scatter(
        x=eq["Date"], y=eq["Drawdown_Pct"], mode="lines", name="Drawdown %",
        line=dict(color=COLORS["loss"], width=1.6),
        fill="tozeroy", fillcolor="rgba(255,77,109,0.16)",
    ), row=2, col=1)
    apply_plotly_theme(fig_px, height=440, title="Trade Entry / Exit Markers & Drawdown (%)")
    st.plotly_chart(fig_px, use_container_width=True)

    st.markdown("#### Backtest Trade History")
    if trades_df.empty:
        st.info("No trades were triggered under the selected strategy parameters and period.")
    else:
        st.dataframe(trades_df, use_container_width=True, hide_index=True, height=300)

    render_disclaimer("Historical backtesting results do not guarantee future performance. Real markets involve liquidity gaps, taxes, and execution slippage.")

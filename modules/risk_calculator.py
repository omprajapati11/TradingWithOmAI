"""
Position Sizing & Risk-Reward Calculator page for TradingWithOm AI.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from config import COLORS
from utils.calculations import calculate_risk_position
from utils.ui import (
    apply_plotly_theme,
    format_currency,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
)


def render_risk_calculator_page() -> None:
    render_page_header(
        "Risk Calculator",
        "Mathematically calculate position size, risk budget, stop-loss exposure, and risk-reward ratios.",
        badge_text="Position Sizing",
        badge_kind="primary",
    )

    col_in, col_out = st.columns([1.0, 1.35])

    with col_in:
        with st.container(border=True):
            st.markdown("##### Trade Parameters")
            currency = st.selectbox("Account Currency", ["INR", "USD"], index=0)
            direction = st.radio("Trade Direction", ["Long", "Short"], horizontal=True)
            capital = st.number_input("Trading Capital", min_value=1.0, value=100000.0, step=5000.0, format="%.2f")
            risk_pct = st.slider("Risk per Trade (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

            default_entry = 1000.0
            default_sl = 975.0 if direction == "Long" else 1025.0
            default_tgt = 1060.0 if direction == "Long" else 940.0

            entry_price = st.number_input("Entry Price", min_value=0.01, value=default_entry, step=1.0, format="%.2f")
            stop_loss = st.number_input("Stop Loss Price", min_value=0.01, value=default_sl, step=1.0, format="%.2f")
            target_price = st.number_input("Target Price", min_value=0.01, value=default_tgt, step=1.0, format="%.2f")

    result = calculate_risk_position(capital, risk_pct, entry_price, stop_loss, target_price, direction)

    with col_out:
        if not result["valid"]:
            st.error(result["error"])
        else:
            if result["exceeds_capital"]:
                st.warning(
                    f"Required capital ({format_currency(result['capital_required'], currency)}) exceeds "
                    f"your account capital ({format_currency(capital, currency)}). Consider reducing risk % or using margin only if appropriate."
                )

            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Suggested Position Size", f"{result['position_size']:,} units", f"Exact: {result['exact_qty']:.2f}", tone="primary")
            with k2:
                render_kpi_card("Risk-Reward Ratio", f"1 : {result['rr_ratio']:.2f}", f"Breakeven WR: {result['breakeven_win_rate']:.1f}%", tone="profit" if result["rr_ratio"] >= 2.0 else "warning")
            with k3:
                render_kpi_card("Risk Budget", format_currency(result["risk_budget"], currency), f"{risk_pct:.1f}% of capital")

            st.write("")
            k4, k5, k6 = st.columns(3)
            with k4:
                render_kpi_card("Max Potential Loss", format_currency(-result["max_loss"], currency), f"{result['sl_distance_pct']:.2f}% from entry", tone="loss")
            with k5:
                render_kpi_card("Estimated Potential Profit", format_currency(result["potential_profit"], currency, True), f"{result['tgt_distance_pct']:.2f}% from entry", tone="profit")
            with k6:
                render_kpi_card("Capital Required", format_currency(result["capital_required"], currency), f"{result['capital_usage_pct']:.1f}% utilization")

            st.write("")
            # Visual Risk-Reward Price Ladder
            fig = go.Figure()
            fig.add_hrect(
                y0=min(entry_price, target_price), y1=max(entry_price, target_price),
                fillcolor="rgba(0, 200, 150, 0.14)", line_width=0,
                annotation_text=f"Reward Zone (+{format_currency(result['potential_profit'], currency)})",
                annotation_position="top left",
            )
            fig.add_hrect(
                y0=min(entry_price, stop_loss), y1=max(entry_price, stop_loss),
                fillcolor="rgba(255, 77, 109, 0.15)", line_width=0,
                annotation_text=f"Risk Zone (-{format_currency(result['max_loss'], currency)})",
                annotation_position="bottom left",
            )
            fig.add_hline(y=target_price, line_color=COLORS["profit"], line_width=2.5, line_dash="dash",
                          annotation_text=f"Target: {format_currency(target_price, currency)}", annotation_position="right")
            fig.add_hline(y=entry_price, line_color=COLORS["primary"], line_width=2.5,
                          annotation_text=f"Entry ({direction}): {format_currency(entry_price, currency)}", annotation_position="right")
            fig.add_hline(y=stop_loss, line_color=COLORS["loss"], line_width=2.5, line_dash="dash",
                          annotation_text=f"Stop Loss: {format_currency(stop_loss, currency)}", annotation_position="right")

            pad = max(result["risk_per_share"], result["reward_per_share"]) * 0.25
            y_min = min(entry_price, stop_loss, target_price) - pad
            y_max = max(entry_price, stop_loss, target_price) + pad
            fig.update_yaxes(range=[y_min, y_max], title=f"Price ({currency})")
            fig.update_xaxes(visible=False, range=[0, 1])
            apply_plotly_theme(fig, height=310, title="Visual Risk-Reward Zone")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Formulas Used"):
                st.markdown(
                    """
                    - **Risk Budget** = Trading Capital × (Risk % ÷ 100)
                    - **Risk per Unit** = |Entry Price − Stop Loss|
                    - **Position Size** = floor(Risk Budget ÷ Risk per Unit)
                    - **Reward per Unit** = |Target Price − Entry Price|
                    - **Risk-Reward Ratio** = Reward per Unit ÷ Risk per Unit
                    - **Breakeven Win Rate** = 1 ÷ (1 + R:R) × 100%
                    """
                )

    render_disclaimer("Educational risk-sizing tool only. Does not account for slippage, gap risk, or brokerage charges, and is not personalized investment advice.")

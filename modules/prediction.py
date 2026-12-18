"""
AI Stock Prediction page for TradingWithOm AI.

Trains Random Forest and Logistic Regression classifiers ONLY on request,
caches results, uses strict chronological splitting & walk-forward validation,
compares against a majority-class baseline, and transparently documents limitations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import COLORS, MARKET_INSTRUMENTS, PERIOD_OPTIONS
from utils.market_data import fetch_stock_history
from utils.ml_model import train_and_evaluate_models
from utils.ui import (
    apply_plotly_theme,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


@st.cache_data(ttl=1800, show_spinner=False)
def _run_ml_cached(
    symbol: str,
    period_code: str,
    prefer_offline: bool,
    test_ratio: float,
    rf_estimators: int,
    rf_max_depth: int,
    cache_version: str,
):
    res = fetch_stock_history(symbol, period=period_code, prefer_offline=prefer_offline)
    df = res["data"]
    if df is None or df.empty:
        return {"ok": False, "error": res["error"] or "No market data available."}, res
    ml_res = train_and_evaluate_models(
        df,
        test_ratio=test_ratio,
        rf_estimators=rf_estimators,
        rf_max_depth=rf_max_depth,
    )
    return ml_res, res


def render_prediction_page(prefer_offline: bool = False) -> None:
    render_page_header(
        "AI Stock Prediction",
        "Chronological Scikit-learn pipeline estimating next-trading-day closing direction (Up vs Down/Flat).",
        badge_text="Educational ML Lab",
        badge_kind="primary",
    )

    known_symbols = [item["symbol"] for item in MARKET_INSTRUMENTS]
    default_sym = st.session_state.get("selected_stock_symbol", "RELIANCE.NS")
    if default_sym not in known_symbols:
        known_symbols = [default_sym] + known_symbols

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.0, 1.0])
        preset = c1.selectbox("Select Symbol", known_symbols, index=known_symbols.index(default_sym), key="ml_sym")
        custom_sym = c2.text_input("Or Custom Symbol", placeholder="e.g. TCS.NS, AAPL", key="ml_custom")
        ml_periods = ["1 Year", "2 Years", "5 Years"]
        period_lbl = c3.selectbox("Training History", ml_periods, index=1, key="ml_period")
        test_pct = c4.slider("Test Split (%)", 15, 35, 25, step=5)

        h1, h2, h3 = st.columns([1.2, 1.2, 1.0])
        rf_est = h1.slider("RF Trees (n_estimators)", 50, 400, 200, step=50)
        rf_depth = h2.slider("RF Max Depth", 3, 12, 5, step=1)
        h3.write("")
        run_btn = h3.button("Train & Evaluate Models", type="primary", use_container_width=True)

    symbol = custom_sym.strip().upper() if custom_sym.strip() else preset
    period_code = PERIOD_OPTIONS[period_lbl]

    state_key = "ml_last_result"
    if run_btn:
        with st.spinner(f"Training Random Forest & Logistic Regression on {symbol} ({period_lbl})..."):
            ml_res, data_res = _run_ml_cached(
                symbol, period_code, prefer_offline, test_pct / 100.0, rf_est, rf_depth,
                cache_version=data_res_key(prefer_offline),
            )
            st.session_state[state_key] = {
                "symbol": symbol,
                "period": period_lbl,
                "ml": ml_res,
                "source": data_res["source"],
                "is_demo": data_res["is_demo"],
                "last_ts": data_res["last_timestamp"],
            }

    if state_key not in st.session_state:
        render_empty_state(
            "Model not trained yet",
            "Select a stock symbol, configure hyperparameters if desired, and click 'Train & Evaluate Models'. "
            "Models are trained on demand using chronological train/test splitting to avoid future data leakage.",
        )
        return

    payload = st.session_state[state_key]
    ml = payload["ml"]
    if not ml.get("ok"):
        st.error(ml.get("error", "Model training failed."))
        return

    st.caption(
        f"**Instrument:** {payload['symbol']} | **Source:** {payload['source']} | "
        f"**Train:** {ml['train_start']} → {ml['train_end']} ({ml['train_count']} rows) | "
        f"**Test:** {ml['test_start']} → {ml['test_end']} ({ml['test_count']} rows) | "
        f"**Inference Candle:** {ml['inference_date']}"
    )
    if payload["is_demo"]:
        st.warning("Note: Model trained on offline demonstration CSV (synthetic prices). Metrics reflect model behavior on synthetic data.")

    rf = ml["models"]["Random Forest"]
    lr = ml["models"]["Logistic Regression"]
    base = ml["models"]["Baseline (Majority)"]

    # Next-day Probability Estimates
    st.markdown("#### Next-Day Direction Probability Estimate (Latest Completed Candle)")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("RF Up Probability", f"{rf['prob_up']:.1f}%", f"Down: {rf['prob_down']:.1f}%", tone="profit" if rf["prob_up"] >= 50 else "loss")
    with p2:
        render_kpi_card("LR Up Probability", f"{lr['prob_up']:.1f}%", f"Down: {lr['prob_down']:.1f}%", tone="profit" if lr["prob_up"] >= 50 else "loss")
    with p3:
        render_kpi_card("RF Test Accuracy", f"{rf['accuracy']:.1f}%", f"Walk-Fwd: {rf['wf_accuracy']:.1f}%", tone="primary")
    with p4:
        render_kpi_card("LR Test Accuracy", f"{lr['accuracy']:.1f}%", f"Walk-Fwd: {lr['wf_accuracy']:.1f}%", tone="primary")

    st.write("")
    # Probability gauge bars
    col_g1, col_g2 = st.columns(2)
    for col, name, info in [(col_g1, "Random Forest", rf), (col_g2, "Logistic Regression", lr)]:
        with col:
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Bar(
                y=[name], x=[info["prob_up"]], name="Upward %", orientation="h",
                marker_color=COLORS["profit"], text=[f"Up {info['prob_up']:.1f}%"], textposition="inside",
            ))
            fig_prob.add_trace(go.Bar(
                y=[name], x=[info["prob_down"]], name="Down/Flat %", orientation="h",
                marker_color=COLORS["loss"], text=[f"Down {info['prob_down']:.1f}%"], textposition="inside",
            ))
            fig_prob.update_layout(barmode="stack")
            apply_plotly_theme(fig_prob, height=130, title=f"{name} — Next-Day Estimate")
            fig_prob.update_xaxes(range=[0, 100], showticklabels=False)
            st.plotly_chart(fig_prob, use_container_width=True)

    # Metrics Table + Comparison Chart
    st.markdown("#### Model Evaluation vs Majority-Class Baseline")
    comp_rows = []
    for m_name, m_info in ml["models"].items():
        comp_rows.append({
            "Model": m_name if m_name != "Baseline (Majority)" else f"Baseline ({ml['baseline_label']})",
            "Accuracy (%)": m_info["accuracy"],
            "Walk-Fwd Acc (%)": m_info["wf_accuracy"],
            "Precision (%)": m_info["precision"],
            "Recall (%)": m_info["recall"],
            "F1 Score (%)": m_info["f1"],
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_cmp, col_fi = st.columns([1.15, 1.15])
    with col_cmp:
        fig_cmp = go.Figure()
        metrics_keys = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
        bar_cols = [COLORS["primary"], COLORS["profit"], "#64748B"]
        for i, row in comp_df.iterrows():
            fig_cmp.add_trace(go.Bar(
                name=row["Model"], x=metrics_keys,
                y=[row[k] for k in metrics_keys],
                marker_color=bar_cols[i % len(bar_cols)],
            ))
        fig_cmp.update_layout(barmode="group")
        apply_plotly_theme(fig_cmp, height=330, title="Model Comparison Chart")
        fig_cmp.update_yaxes(range=[0, 105])
        st.plotly_chart(fig_cmp, use_container_width=True)

    with col_fi:
        rf_imp = ml["rf_importance"].head(12).sort_values("importance", ascending=True)
        fig_fi = go.Figure(go.Bar(
            x=rf_imp["importance"], y=rf_imp["label"], orientation="h",
            marker_color=COLORS["primary"],
        ))
        apply_plotly_theme(fig_fi, height=330, title="Random Forest Feature Importance (Top 12)")
        st.plotly_chart(fig_fi, use_container_width=True)

    # Confusion Matrices
    st.markdown("#### Confusion Matrices (Chronological Hold-Out Test Set)")
    cm1, cm2 = st.columns(2)
    for col, title_name, cm_vals in [
        (cm1, "Random Forest", rf["confusion_matrix"]),
        (cm2, "Logistic Regression", lr["confusion_matrix"]),
    ]:
        with col:
            z = np.array(cm_vals)
            fig_cm = go.Figure(go.Heatmap(
                z=z,
                x=["Pred Down/Flat", "Pred Up"],
                y=["Actual Down/Flat", "Actual Up"],
                text=z, texttemplate="%{text}",
                textfont=dict(size=16, color="#F8FAFC"),
                colorscale=[[0, "#0F172A"], [1, COLORS["primary"]]],
                showscale=False,
            ))
            apply_plotly_theme(fig_cm, height=270, title=f"{title_name} Confusion Matrix")
            st.plotly_chart(fig_cm, use_container_width=True)

    with st.expander("Methodology & Model Limitations (Important for Viva & Research)"):
        st.markdown(
            f"""
            - **Target Definition:** Binary label `1` if `Close[t+1] > Close[t]`, else `0`.
            - **Anti-Leakage Design:** All features use lag-safe values up to candle `t`. The latest completed candle (`{ml['inference_date']}`) is excluded from training/testing and reserved exclusively for next-day inference.
            - **Validation:** Chronological split (no random shuffling) plus expanding-window `TimeSeriesSplit` walk-forward validation.
            - **Baseline Comparison:** Always compares against predicting the training majority class (`{ml['baseline_label']}`). In efficient markets, beating a naive baseline consistently out-of-sample is genuinely difficult.
            - **Limitations:** Financial returns are noisy and non-stationary. This model ignores news, earnings, macroeconomic events, order-book flow, slippage, and brokerage. Probabilities are **statistical estimates**, not guarantees or trading advice.
            """
        )

    render_disclaimer("Academic ML demonstration only. Do not treat predicted probabilities as financial advice or guaranteed future returns.")


def data_res_key(prefer_offline: bool) -> str:
    return "offline" if prefer_offline else "online"

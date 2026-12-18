"""
Intelligent Trade Review page for TradingWithOm AI.

Pure local, transparent, rule-based analytics engine (no external AI API
and NOT a generative chatbot). Dynamically computes all numbers from the
user's actual stored journal records.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
import streamlit as st

from utils.calculations import calculate_journal_analytics
from utils.database import get_trades
from utils.ui import (
    format_currency,
    render_disclaimer,
    render_empty_state,
    render_insight_card,
    render_kpi_card,
    render_page_header,
)


def generate_rule_based_insights(trades_df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Analyze journal trades using explicit quantitative rules and return
    actionable educational insights sorted by priority.
    """
    insights: List[Dict[str, str]] = []
    if trades_df is None or trades_df.empty:
        return insights

    df = trades_df.copy().sort_values(by=["trade_date_dt", "id"], ascending=[True, True])
    total = len(df)
    stats = calculate_journal_analytics(df)

    # 1. Emotional trading patterns
    negative_emotions = ["FOMO", "Revenge Trading", "Greed", "Fear"]
    for emo in negative_emotions:
        sub = df[df["emotion"] == emo]
        if len(sub) >= 2:
            net = float(sub["net_pnl"].sum())
            wr = float((sub["outcome"] == "Win").mean() * 100.0)
            if net < 0:
                insights.append({
                    "category": "Psychology",
                    "tone": "loss",
                    "title": f"{emo} Trades Cost {format_currency(abs(net), 'INR')}",
                    "body": (
                        f"You recorded {len(sub)} {emo} trade(s) with a net loss of {format_currency(abs(net), 'INR')} "
                        f"and a win rate of {wr:.1f}%. Consider enforcing a cool-off checklist before entering under {emo}."
                    ),
                })
            elif wr >= 55 and len(sub) >= 3:
                insights.append({
                    "category": "Psychology",
                    "tone": "warning",
                    "title": f"{emo} Trades Profitable ({len(sub)} trades)",
                    "body": (
                        f"Your {len(sub)} {emo} trade(s) happened to finish net positive ({format_currency(net, 'INR', True)}). "
                        f"Verify whether those wins followed your setup rules rather than luck."
                    ),
                })

    # 2. Frequent mistakes
    mis_df = df[~df["mistakes"].isin(["", "None", "nan"])].dropna(subset=["mistakes"])
    if not mis_df.empty:
        top_mis = (
            mis_df.groupby("mistakes", as_index=False)
            .agg(count=("id", "count"), net_pnl=("net_pnl", "sum"))
            .sort_values("count", ascending=False)
        )
        for _, mrow in top_mis.head(3).iterrows():
            tone = "loss" if mrow["net_pnl"] < 0 else "warning"
            insights.append({
                "category": "Mistakes",
                "tone": tone,
                "title": f"Recurring Mistake: {mrow['mistakes']} ({int(mrow['count'])}x)",
                "body": (
                    f"The mistake '{mrow['mistakes']}' appeared in {int(mrow['count'])} trade(s) "
                    f"({int(mrow['count']) / total * 100:.1f}% of journal) with combined P&L of "
                    f"{format_currency(mrow['net_pnl'], 'INR', True)}."
                ),
            })

    # 3. Stop-loss discipline check
    no_sl = df[df["stop_loss"] <= 0]
    if len(no_sl) > 0:
        pct_no_sl = len(no_sl) / total * 100.0
        net_no_sl = float(no_sl["net_pnl"].sum())
        insights.append({
            "category": "Risk Management",
            "tone": "loss" if pct_no_sl >= 15 or net_no_sl < 0 else "warning",
            "title": f"Inconsistent Stop-Loss Usage ({len(no_sl)}/{total} trades)",
            "body": (
                f"{len(no_sl)} trade(s) ({pct_no_sl:.1f}%) were logged without a stop-loss level. "
                f"Their combined P&L was {format_currency(net_no_sl, 'INR', True)}. "
                "Defining a stop loss beforehand enables exact R-multiple tracking and downside control."
            ),
        })

    # 4. Best and weakest strategy comparisons
    strat_grp = (
        df.groupby("strategy", as_index=False)
        .agg(trades=("id", "count"), net_pnl=("net_pnl", "sum"), win_rate=("outcome", lambda s: (s == "Win").mean() * 100.0))
    )
    strat_valid = strat_grp[strat_grp["trades"] >= 3]
    if len(strat_valid) >= 2:
        best = strat_valid.sort_values(["win_rate", "net_pnl"], ascending=[False, False]).iloc[0]
        worst = strat_valid.sort_values(["net_pnl", "win_rate"], ascending=[True, True]).iloc[0]
        if best["strategy"] != worst["strategy"]:
            insights.append({
                "category": "Strategy",
                "tone": "profit",
                "title": f"Strongest Setup: {best['strategy']}",
                "body": (
                    f"Your {best['strategy']} strategy recorded a {best['win_rate']:.1f}% win rate across "
                    f"{int(best['trades'])} trade(s) with net P&L of {format_currency(best['net_pnl'], 'INR', True)} — "
                    "higher historical win rate than your other recorded strategies."
                ),
            })
            if worst["net_pnl"] < 0:
                insights.append({
                    "category": "Strategy",
                    "tone": "loss",
                    "title": f"Underperforming Setup: {worst['strategy']}",
                    "body": (
                        f"Your {worst['strategy']} strategy has a net loss of {format_currency(abs(worst['net_pnl']), 'INR')} "
                        f"over {int(worst['trades'])} trade(s) ({worst['win_rate']:.1f}% win rate). "
                        "Consider reviewing entry criteria or paper-testing refinements."
                    ),
                })

    # 5. Overtrading detection (days with >= 4 trades)
    daily_counts = df.groupby("trade_date", as_index=False).agg(trades=("id", "count"), net_pnl=("net_pnl", "sum"))
    busy_days = daily_counts[daily_counts["trades"] >= 4]
    if not busy_days.empty:
        busy_pnl = float(busy_days["net_pnl"].sum())
        insights.append({
            "category": "Overtrading",
            "tone": "loss" if busy_pnl < 0 else "warning",
            "title": f"High-Frequency Trading Days Detected ({len(busy_days)} day(s))",
            "body": (
                f"You executed 4 or more trades on {len(busy_days)} day(s) "
                f"(combined P&L: {format_currency(busy_pnl, 'INR', True)}). "
                "Track whether high trade count correlates with fatigue or lower setup quality."
            ),
        })

    # 6. Trading after consecutive losses (2+ losses immediately prior)
    after_loss_pnls = []
    outcomes = df["outcome"].tolist()
    pnls = df["net_pnl"].tolist()
    for i in range(2, len(outcomes)):
        if outcomes[i - 1] == "Loss" and outcomes[i - 2] == "Loss":
            after_loss_pnls.append(float(pnls[i]))
    if len(after_loss_pnls) >= 2:
        al_sum = sum(after_loss_pnls)
        al_wr = sum(1 for p in after_loss_pnls if p > 0) / len(after_loss_pnls) * 100.0
        insights.append({
            "category": "Psychology",
            "tone": "loss" if al_sum < 0 else "profit",
            "title": f"Performance After 2 Consecutive Losses ({len(after_loss_pnls)} trades)",
            "body": (
                f"Trades taken immediately after 2 back-to-back losses had a win rate of {al_wr:.1f}% "
                f"and combined P&L of {format_currency(al_sum, 'INR', True)}."
            ),
        })

    # 7. Excessive position sizing (risk > 2x median planned risk)
    risk_pos = df[df["risk_amount"] > 0]
    if len(risk_pos) >= 5:
        median_risk = float(risk_pos["risk_amount"].median())
        oversized = risk_pos[risk_pos["risk_amount"] > median_risk * 2.0]
        if len(oversized) > 0:
            ov_pnl = float(oversized["net_pnl"].sum())
            insights.append({
                "category": "Risk Management",
                "tone": "warning" if ov_pnl >= 0 else "loss",
                "title": f"Oversized Risk Trades ({len(oversized)} trade(s) > 2× median risk)",
                "body": (
                    f"{len(oversized)} trade(s) carried planned risk above {format_currency(median_risk * 2.0, 'INR')} "
                    f"(your median risk is {format_currency(median_risk, 'INR')}). "
                    f"Combined P&L on these trades: {format_currency(ov_pnl, 'INR', True)}."
                ),
            })

    # 8. Risk-reward & charge drag summary
    if stats["gross_profit"] > 0 and stats["total_charges"] > 0:
        drag_pct = stats["total_charges"] / (stats["gross_profit"] + stats["gross_loss"]) * 100.0 if (stats["gross_profit"] + stats["gross_loss"]) > 0 else 0.0
        if drag_pct >= 8.0:
            insights.append({
                "category": "Costs",
                "tone": "warning",
                "title": f"Brokerage & Charges Represent {drag_pct:.1f}% of Gross Activity",
                "body": (
                    f"Total recorded charges are {format_currency(stats['total_charges'], 'INR')}. "
                    "Focusing on higher-quality setups can reduce fee drag."
                ),
            })

    return insights


def render_trade_review_page(db_path: str) -> None:
    trades_df = get_trades(db_path)
    demo_count = int((trades_df["is_demo"] == 1).sum()) if not trades_df.empty else 0

    render_page_header(
        "Intelligent Trade Review",
        "Transparent local rule-based diagnostics highlighting mistakes, emotions, risk violations, and strategy edges.",
        badge_text="Rule-Based Insights",
        badge_kind="primary",
    )

    if trades_df.empty:
        render_empty_state(
            "No journal records to review",
            "Log trades in the Trading Journal or enable Demo Mode in the sidebar to run the rule-based trade review engine.",
        )
        return

    if len(trades_df) < 10:
        st.warning(
            f"Limited sample size ({len(trades_df)} trades). Rule-based patterns become more meaningful with at least 15–30 recorded trades."
        )
    elif demo_count > 0:
        st.info(f"Analysis includes {demo_count} synthetic demonstration trade(s). All metrics are dynamically calculated from stored records.")

    insights = generate_rule_based_insights(trades_df)
    stats = calculate_journal_analytics(trades_df)

    # Summary Row
    k1, k2, k3, k4 = st.columns(4)
    no_sl_cnt = int((trades_df["stop_loss"] <= 0).sum())
    mistake_cnt = int((~trades_df["mistakes"].isin(["", "None"])).sum())
    with k1:
        render_kpi_card("Rules Triggered", str(len(insights)), f"From {stats['total_trades']} trades", tone="primary")
    with k2:
        render_kpi_card("Trades with Mistakes", f"{mistake_cnt}", f"{mistake_cnt / len(trades_df) * 100:.1f}% of journal", tone="loss" if mistake_cnt > 0 else "profit")
    with k3:
        render_kpi_card("Missing Stop Loss", f"{no_sl_cnt}", f"{no_sl_cnt / len(trades_df) * 100:.1f}% of journal", tone="warning" if no_sl_cnt > 0 else "profit")
    with k4:
        render_kpi_card("Discipline Score*", f"{max(0, 100 - int((no_sl_cnt + mistake_cnt) / max(1, len(trades_df)) * 50))}/100", "Heuristic index", tone="primary")

    st.write("")
    categories = ["All"] + sorted(set(i["category"] for i in insights))
    sel_cat = st.radio("Filter Insight Category", categories, horizontal=True)

    filtered_insights = [i for i in insights if sel_cat == "All" or i["category"] == sel_cat]
    if not filtered_insights:
        render_empty_state("No alerts triggered", "No rule violations or notable patterns matched this filter.")
    else:
        for ins in filtered_insights:
            render_insight_card(f"[{ins['category']}] {ins['title']}", ins["body"], tone=ins["tone"])

    with st.expander("How This Engine Works (Rule-Based Transparency)"):
        st.markdown(
            """
            This module is **NOT** a generative AI chatbot and uses **zero external APIs**.
            It executes deterministic Python/Pandas rules directly against your SQLite journal:
            - **Emotional Patterns:** Groups trades by recorded emotion (`FOMO`, `Revenge Trading`, `Greed`, `Fear`) and aggregates net P&L and win rate.
            - **Mistake Frequency:** Counts non-empty mistake tags and quantifies their dollar/rupee impact.
            - **Risk Discipline:** Flags missing stop-loss entries and trades exceeding 2× your median planned risk amount.
            - **Overtrading:** Highlights calendar days with 4 or more executed trades.
            - **Tilt Check:** Evaluates trades executed immediately after 2 consecutive losses.
            - **Strategy Edge:** Compares strategies with at least 3 recorded trades by win rate and net P&L.
            """
        )

    render_disclaimer("*Discipline Score is a simple educational heuristic derived from mistake and stop-loss frequency. Rule-based insights reflect past data only.")

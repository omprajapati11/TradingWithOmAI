"""
Trading Journal page for TradingWithOm AI.

Supports full CRUD (Add, Edit, Delete, View), live financial preview
(Gross/Net P&L, Risk, Planned R:R, Realized R), multi-criteria filters,
and documented CSV import/export.
"""

from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from config import (
    EMOTION_OPTIONS,
    MARKET_SEGMENTS,
    MISTAKE_OPTIONS,
    STRATEGY_OPTIONS,
    TIMEFRAME_OPTIONS,
)
from utils.calculations import calculate_trade_metrics
from utils.database import add_trade, delete_trade, get_trades, import_trades_csv, update_trade
from utils.ui import format_currency, render_empty_state, render_kpi_card, render_page_header


CSV_TEMPLATE_DF = pd.DataFrame([
    {
        "trade_date": "2026-12-01",
        "instrument": "RELIANCE.NS",
        "market_segment": "Equity (NSE/BSE)",
        "direction": "Long",
        "entry_price": 2850.00,
        "exit_price": 2915.00,
        "quantity": 10,
        "stop_loss": 2820.00,
        "target": 2925.00,
        "charges": 42.50,
        "strategy": "Breakout",
        "timeframe": "15m",
        "entry_reason": "Volume breakout above previous day high",
        "exit_reason": "Target zone achieved",
        "emotion": "Confident",
        "mistakes": "None",
        "notes": "Clean setup following plan",
    }
])


def _validate_trade_inputs(instrument: str, entry: float, exit_p: float, qty: float, sl: float, tgt: float, direction: str) -> str | None:
    if not instrument.strip():
        return "Instrument name is required."
    if entry <= 0 or exit_p <= 0:
        return "Entry price and Exit price must be greater than zero."
    if qty <= 0:
        return "Quantity must be greater than zero."
    if sl < 0 or tgt < 0:
        return "Stop Loss and Target cannot be negative."
    if sl > 0:
        if direction == "Long" and sl >= entry:
            return "For a Long trade, Stop Loss should be below Entry Price (or leave 0 for none)."
        if direction == "Short" and sl <= entry:
            return "For a Short trade, Stop Loss should be above Entry Price (or leave 0 for none)."
    if tgt > 0:
        if direction == "Long" and tgt <= entry:
            return "For a Long trade, Target should be above Entry Price (or leave 0 for none)."
        if direction == "Short" and tgt >= entry:
            return "For a Short trade, Target should be below Entry Price (or leave 0 for none)."
    return None


def render_journal_page(db_path: str) -> None:
    trades_df = get_trades(db_path)
    demo_count = int((trades_df["is_demo"] == 1).sum()) if not trades_df.empty else 0
    badge = f"{demo_count} Demo Records" if demo_count > 0 else "Live Journal"
    render_page_header(
        "Trading Journal",
        "Log, manage, filter, and audit every trade with automatic P&L and R-multiple calculations.",
        badge_text=badge,
        badge_kind="warning" if demo_count > 0 else "profit",
    )

    tab_log, tab_add, tab_edit, tab_csv = st.tabs([
        "Trade Log", "Add Trade", "Edit / Delete", "CSV Import & Export"
    ])

    # ------------------------------------------------------------------
    # TAB 1: Trade Log with filters
    # ------------------------------------------------------------------
    with tab_log:
        if trades_df.empty:
            render_empty_state(
                "No trades recorded yet",
                "Add your first trade in the 'Add Trade' tab, import a CSV, or enable Demo Mode in the sidebar to explore sample data.",
            )
        else:
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns(5)
                min_dt = trades_df["trade_date_dt"].min().date() if trades_df["trade_date_dt"].notna().any() else date.today()
                max_dt = trades_df["trade_date_dt"].max().date() if trades_df["trade_date_dt"].notna().any() else date.today()
                date_range = c1.date_input("Date Range", value=(min_dt, max_dt), key="j_date_filter")
                symbols = ["All"] + sorted(trades_df["instrument"].dropna().unique().tolist())
                sel_sym = c2.selectbox("Symbol", symbols, key="j_sym_filter")
                strats = ["All"] + sorted(trades_df["strategy"].dropna().unique().tolist())
                sel_strat = c3.selectbox("Strategy", strats, key="j_strat_filter")
                emos = ["All"] + sorted(trades_df["emotion"].dropna().unique().tolist())
                sel_emo = c4.selectbox("Emotion", emos, key="j_emo_filter")
                sel_out = c5.selectbox("Outcome", ["All", "Win", "Loss", "Breakeven"], key="j_out_filter")

            filtered = trades_df.copy()
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                s_dt, e_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
                filtered = filtered[(filtered["trade_date_dt"] >= s_dt) & (filtered["trade_date_dt"] <= e_dt)]
            if sel_sym != "All":
                filtered = filtered[filtered["instrument"] == sel_sym]
            if sel_strat != "All":
                filtered = filtered[filtered["strategy"] == sel_strat]
            if sel_emo != "All":
                filtered = filtered[filtered["emotion"] == sel_emo]
            if sel_out != "All":
                filtered = filtered[filtered["outcome"] == sel_out]

            # Quick summary KPIs for filtered view
            m1, m2, m3, m4 = st.columns(4)
            net_sum = float(filtered["net_pnl"].sum()) if not filtered.empty else 0.0
            win_pct = ((filtered["outcome"] == "Win").mean() * 100.0) if not filtered.empty else 0.0
            avg_r = float(filtered.loc[filtered["risk_amount"] > 0, "realized_r"].mean()) if (not filtered.empty and (filtered["risk_amount"] > 0).any()) else 0.0
            with m1:
                render_kpi_card("Filtered Trades", str(len(filtered)), f"of {len(trades_df)} total")
            with m2:
                render_kpi_card("Net P&L", format_currency(net_sum, "INR", show_sign=True), "After charges", tone="profit" if net_sum >= 0 else "loss")
            with m3:
                render_kpi_card("Win Rate", f"{win_pct:.1f}%", f"{int((filtered['outcome']=='Win').sum())} wins" if not filtered.empty else "0 wins", tone="primary")
            with m4:
                render_kpi_card("Avg Realized R", f"{avg_r:+.2f}R", "Trades with stop loss", tone="profit" if avg_r > 0 else ("loss" if avg_r < 0 else "default"))

            st.write("")
            if filtered.empty:
                render_empty_state("No matching trades", "Adjust your filter criteria above to display recorded trades.")
            else:
                display_cols = [
                    "id", "trade_date", "instrument", "market_segment", "direction",
                    "entry_price", "exit_price", "quantity", "stop_loss", "target",
                    "charges", "gross_pnl", "net_pnl", "planned_rr", "realized_r",
                    "profit_pct", "outcome", "strategy", "timeframe", "emotion", "mistakes", "is_demo",
                ]
                view_df = filtered[display_cols].sort_values(by=["trade_date", "id"], ascending=[False, False]).copy()
                view_df["is_demo"] = view_df["is_demo"].map({1: "DEMO", 0: "User"})
                view_df = view_df.rename(columns={
                    "id": "ID", "trade_date": "Date", "instrument": "Instrument",
                    "market_segment": "Segment", "direction": "Side",
                    "entry_price": "Entry", "exit_price": "Exit", "quantity": "Qty",
                    "stop_loss": "SL", "target": "Target", "charges": "Charges",
                    "gross_pnl": "Gross P&L", "net_pnl": "Net P&L", "planned_rr": "Plan R:R",
                    "realized_r": "Realized R", "profit_pct": "Return %", "outcome": "Outcome",
                    "strategy": "Strategy", "timeframe": "TF", "emotion": "Emotion",
                    "mistakes": "Mistake", "is_demo": "Tag",
                })
                st.dataframe(view_df, use_container_width=True, hide_index=True, height=440)

    # ------------------------------------------------------------------
    # TAB 2: Add New Trade
    # ------------------------------------------------------------------
    with tab_add:
        with st.form("add_trade_form", clear_on_submit=True):
            st.markdown("##### Trade Execution Details")
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            t_date = r1c1.date_input("Trade Date", value=date.today())
            t_inst = r1c2.text_input("Instrument Name", placeholder="e.g. RELIANCE.NS or NIFTY FUT")
            t_seg = r1c3.selectbox("Market Segment", MARKET_SEGMENTS)
            t_dir = r1c4.selectbox("Direction", ["Long", "Short"])

            r2c1, r2c2, r2c3, r2c4, r2c5, r2c6 = st.columns(6)
            t_entry = r2c1.number_input("Entry Price", min_value=0.0, value=100.0, step=0.5, format="%.2f")
            t_exit = r2c2.number_input("Exit Price", min_value=0.0, value=105.0, step=0.5, format="%.2f")
            t_qty = r2c3.number_input("Quantity", min_value=0.0, value=10.0, step=1.0, format="%.2f")
            t_sl = r2c4.number_input("Stop Loss (0 = none)", min_value=0.0, value=95.0, step=0.5, format="%.2f")
            t_tgt = r2c5.number_input("Target (0 = none)", min_value=0.0, value=110.0, step=0.5, format="%.2f")
            t_chg = r2c6.number_input("Brokerage & Charges", min_value=0.0, value=20.0, step=1.0, format="%.2f")

            st.markdown("##### Setup & Psychology")
            r3c1, r3c2, r3c3, r3c4 = st.columns(4)
            t_strat = r3c1.selectbox("Strategy", STRATEGY_OPTIONS)
            t_tf = r3c2.selectbox("Timeframe", TIMEFRAME_OPTIONS, index=2)
            t_emo = r3c3.selectbox("Emotion", EMOTION_OPTIONS, index=5)
            t_mis = r3c4.selectbox("Mistake", MISTAKE_OPTIONS)

            r4c1, r4c2 = st.columns(2)
            t_entry_reason = r4c1.text_input("Entry Reason", placeholder="Why did you take this setup?")
            t_exit_reason = r4c2.text_input("Exit Reason", placeholder="Why did you close this trade?")
            t_notes = st.text_area("Notes", height=70, placeholder="Additional context or post-trade lesson...")

            submitted = st.form_submit_button("Save Trade to Journal", type="primary")
            if submitted:
                err = _validate_trade_inputs(t_inst, t_entry, t_exit, t_qty, t_sl, t_tgt, t_dir)
                if err:
                    st.error(err)
                else:
                    calc = calculate_trade_metrics(t_dir, t_entry, t_exit, t_qty, t_sl, t_tgt, t_chg)
                    new_id = add_trade(db_path, {
                        "trade_date": t_date.strftime("%Y-%m-%d"),
                        "instrument": t_inst.strip().upper(),
                        "market_segment": t_seg,
                        "direction": t_dir,
                        "entry_price": t_entry,
                        "exit_price": t_exit,
                        "quantity": t_qty,
                        "stop_loss": t_sl,
                        "target": t_tgt,
                        "charges": t_chg,
                        "strategy": t_strat,
                        "timeframe": t_tf,
                        "entry_reason": t_entry_reason,
                        "exit_reason": t_exit_reason,
                        "emotion": t_emo,
                        "mistakes": t_mis,
                        "notes": t_notes,
                        "is_demo": 0,
                    })
                    st.success(
                        f"Trade #{new_id} saved ({calc['outcome']}) — "
                        f"Net P&L: {format_currency(calc['net_pnl'], 'INR', show_sign=True)} | "
                        f"Realized R: {calc['realized_r']:+.2f}R"
                    )
                    st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: Edit / Delete existing trade
    # ------------------------------------------------------------------
    with tab_edit:
        if trades_df.empty:
            render_empty_state("No trades to edit", "Record a trade first before editing or deleting.")
        else:
            options = trades_df.sort_values("id", ascending=False)["id"].tolist()
            label_map = {
                int(r["id"]): f"#{int(r['id'])} | {r['trade_date']} | {r['instrument']} ({r['direction']}) | {format_currency(r['net_pnl'], 'INR', show_sign=True)}"
                for _, r in trades_df.iterrows()
            }
            selected_id = st.selectbox("Select Trade to Edit or Delete", options, format_func=lambda x: label_map[int(x)])
            row = trades_df[trades_df["id"] == selected_id].iloc[0]

            with st.form("edit_trade_form"):
                c1, c2, c3, c4 = st.columns(4)
                e_date = c1.date_input("Trade Date", value=pd.to_datetime(row["trade_date"]).date())
                e_inst = c2.text_input("Instrument", value=str(row["instrument"]))
                seg_idx = MARKET_SEGMENTS.index(row["market_segment"]) if row["market_segment"] in MARKET_SEGMENTS else 0
                e_seg = c3.selectbox("Segment", MARKET_SEGMENTS, index=seg_idx)
                e_dir = c4.selectbox("Direction", ["Long", "Short"], index=0 if row["direction"] == "Long" else 1)

                d1, d2, d3, d4, d5, d6 = st.columns(6)
                e_entry = d1.number_input("Entry", min_value=0.0, value=float(row["entry_price"]), format="%.2f")
                e_exit = d2.number_input("Exit", min_value=0.0, value=float(row["exit_price"]), format="%.2f")
                e_qty = d3.number_input("Qty", min_value=0.0, value=float(row["quantity"]), format="%.2f")
                e_sl = d4.number_input("Stop Loss", min_value=0.0, value=float(row["stop_loss"]), format="%.2f")
                e_tgt = d5.number_input("Target", min_value=0.0, value=float(row["target"]), format="%.2f")
                e_chg = d6.number_input("Charges", min_value=0.0, value=float(row["charges"]), format="%.2f")

                f1, f2, f3, f4 = st.columns(4)
                s_idx = STRATEGY_OPTIONS.index(row["strategy"]) if row["strategy"] in STRATEGY_OPTIONS else 0
                tf_idx = TIMEFRAME_OPTIONS.index(row["timeframe"]) if row["timeframe"] in TIMEFRAME_OPTIONS else 0
                em_idx = EMOTION_OPTIONS.index(row["emotion"]) if row["emotion"] in EMOTION_OPTIONS else 5
                mi_idx = MISTAKE_OPTIONS.index(row["mistakes"]) if row["mistakes"] in MISTAKE_OPTIONS else 0
                e_strat = f1.selectbox("Strategy", STRATEGY_OPTIONS, index=s_idx)
                e_tf = f2.selectbox("Timeframe", TIMEFRAME_OPTIONS, index=tf_idx)
                e_emo = f3.selectbox("Emotion", EMOTION_OPTIONS, index=em_idx)
                e_mis = f4.selectbox("Mistake", MISTAKE_OPTIONS, index=mi_idx)

                g1, g2 = st.columns(2)
                e_er = g1.text_input("Entry Reason", value=str(row["entry_reason"] or ""))
                e_xr = g2.text_input("Exit Reason", value=str(row["exit_reason"] or ""))
                e_notes = st.text_area("Notes", value=str(row["notes"] or ""), height=70)

                b1, b2 = st.columns([1, 1])
                update_btn = b1.form_submit_button("Update Trade", type="primary")
                delete_btn = b2.form_submit_button("Delete Trade")

                if update_btn:
                    err = _validate_trade_inputs(e_inst, e_entry, e_exit, e_qty, e_sl, e_tgt, e_dir)
                    if err:
                        st.error(err)
                    else:
                        update_trade(db_path, int(selected_id), {
                            "trade_date": e_date.strftime("%Y-%m-%d"),
                            "instrument": e_inst,
                            "market_segment": e_seg,
                            "direction": e_dir,
                            "entry_price": e_entry,
                            "exit_price": e_exit,
                            "quantity": e_qty,
                            "stop_loss": e_sl,
                            "target": e_tgt,
                            "charges": e_chg,
                            "strategy": e_strat,
                            "timeframe": e_tf,
                            "entry_reason": e_er,
                            "exit_reason": e_xr,
                            "emotion": e_emo,
                            "mistakes": e_mis,
                            "notes": e_notes,
                        })
                        st.success(f"Trade #{selected_id} updated.")
                        st.rerun()

                if delete_btn:
                    delete_trade(db_path, int(selected_id))
                    st.warning(f"Trade #{selected_id} deleted.")
                    st.rerun()

    # ------------------------------------------------------------------
    # TAB 4: CSV Import & Export
    # ------------------------------------------------------------------
    with tab_csv:
        col_l, col_r = st.columns(2)
        with col_l:
            with st.container(border=True):
                st.markdown("##### Export Journal CSV")
                st.caption("Download all recorded trades including calculated P&L, R-multiples, and psychology tags.")
                if trades_df.empty:
                    st.info("No trades available to export.")
                else:
                    export_df = trades_df.drop(columns=["trade_date_dt"], errors="ignore")
                    st.download_button(
                        "Download Trading Journal CSV",
                        data=export_df.to_csv(index=False).encode("utf-8"),
                        file_name="tradingwithom_journal.csv",
                        mime="text/csv",
                        type="primary",
                    )

                st.divider()
                st.markdown("##### CSV Import Template")
                st.caption("Required columns: `trade_date`, `instrument`, `direction`, `entry_price`, `exit_price`, `quantity`.")
                st.download_button(
                    "Download CSV Template",
                    data=CSV_TEMPLATE_DF.to_csv(index=False).encode("utf-8"),
                    file_name="trade_import_template.csv",
                    mime="text/csv",
                )

        with col_r:
            with st.container(border=True):
                st.markdown("##### Import Trades from CSV")
                uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="journal_csv_upload")
                if uploaded is not None:
                    try:
                        df_up = pd.read_csv(uploaded)
                        st.dataframe(df_up.head(5), use_container_width=True, hide_index=True)
                        if st.button("Import Valid Rows", type="primary"):
                            count, errs = import_trades_csv(db_path, df_up, is_demo=0)
                            if count > 0:
                                st.success(f"Imported {count} trade(s) into the journal.")
                            if errs:
                                with st.expander(f"View {len(errs)} validation error(s)"):
                                    for e in errs[:30]:
                                        st.write(f"- {e}")
                            if count > 0:
                                st.rerun()
                    except Exception as exc:
                        st.error(f"Could not read CSV file: {exc}")

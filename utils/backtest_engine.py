"""
Historical strategy backtesting engine for TradingWithOm AI.

Prevents look-ahead bias:
  - Signals are computed at the CLOSE of candle `t` using only information
    available at or before `t`.
  - Entries and exits execute strictly at the OPEN of the NEXT candle (`t + 1`).
  - Transaction costs (brokerage/taxes %) and slippage (%) are deducted on
    both buy and sell executions.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from utils.calculations import safe_div
from utils.indicators import compute_ema, compute_rsi, compute_sma


def _generate_signals(
    df: pd.DataFrame,
    strategy: str,
    params: Dict[str, float],
) -> pd.Series:
    """
    Generate target position state series: 1 (hold long), 0 (flat/cash).
    Evaluated at candle close `t`.
    """
    close = df["Close"].astype(float)
    state = pd.Series(0, index=df.index, dtype=int)

    if strategy == "EMA 9 and EMA 21 Crossover":
        fast_p = int(params.get("fast_period", 9))
        slow_p = int(params.get("slow_period", 21))
        ema_fast = compute_ema(close, fast_p)
        ema_slow = compute_ema(close, slow_p)
        state = (ema_fast > ema_slow).astype(int)
        state = state.where(ema_slow.notna(), 0)

    elif strategy == "Moving Average Crossover":
        fast_p = int(params.get("fast_period", 20))
        slow_p = int(params.get("slow_period", 50))
        sma_fast = compute_sma(close, fast_p)
        sma_slow = compute_sma(close, slow_p)
        state = (sma_fast > sma_slow).astype(int)
        state = state.where(sma_slow.notna(), 0)

    elif strategy == "RSI Mean Reversion":
        rsi_p = int(params.get("rsi_period", 14))
        oversold = float(params.get("oversold", 30.0))
        overbought = float(params.get("overbought", 70.0))
        rsi = compute_rsi(close, rsi_p)
        pos = 0
        vals = []
        for val in rsi.values:
            if np.isnan(val):
                vals.append(0)
                continue
            if pos == 0 and val < oversold:
                pos = 1
            elif pos == 1 and val > overbought:
                pos = 0
            vals.append(pos)
        state = pd.Series(vals, index=df.index, dtype=int)

    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    return state


def run_backtest(
    ohlcv_df: pd.DataFrame,
    strategy: str = "EMA 9 and EMA 21 Crossover",
    initial_capital: float = 100000.0,
    commission_pct: float = 0.05,
    slippage_pct: float = 0.05,
    params: Dict[str, float] | None = None,
) -> Dict[str, object]:
    """
    Execute a deterministic long-only historical backtest on OHLCV data.
    Returns summary metrics, equity curve DataFrame, and trade history DataFrame.
    """
    params = params or {}
    if ohlcv_df is None or len(ohlcv_df) < 35:
        return {
            "ok": False,
            "error": "Insufficient historical candles for backtesting (minimum 35 bars required).",
        }

    if initial_capital <= 0:
        return {"ok": False, "error": "Initial capital must be greater than zero."}

    df = ohlcv_df.copy().sort_index()
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float)

    desired_state = _generate_signals(df, strategy, params)
    # Shift by 1 bar so signal known at close[t] drives execution at open[t+1]
    exec_signal = desired_state.shift(1).fillna(0).astype(int)

    comm_rate = max(0.0, float(commission_pct)) / 100.0
    slip_rate = max(0.0, float(slippage_pct)) / 100.0

    cash = float(initial_capital)
    shares = 0.0
    in_position = False
    entry_price_exec = 0.0
    entry_date = None
    entry_cost = 0.0
    entry_capital_used = 0.0

    trades: List[Dict] = []
    equity_rows: List[Dict] = []

    # Buy-and-hold benchmark starts at first candle open
    bh_entry_px = float(df["Open"].iloc[0]) * (1.0 + slip_rate)
    bh_shares = (initial_capital / (bh_entry_px * (1.0 + comm_rate))) if bh_entry_px > 0 else 0.0

    for i in range(len(df)):
        dt = df.index[i]
        o_px = float(df["Open"].iloc[i])
        c_px = float(df["Close"].iloc[i])
        sig = int(exec_signal.iloc[i])

        # Entry execution at next bar open
        if not in_position and sig == 1 and o_px > 0:
            buy_px = o_px * (1.0 + slip_rate)
            # Allocate available cash accounting for commission
            qty = cash / (buy_px * (1.0 + comm_rate))
            if qty > 0:
                trade_val = qty * buy_px
                fee = trade_val * comm_rate
                cash -= (trade_val + fee)
                shares = qty
                in_position = True
                entry_price_exec = buy_px
                entry_date = dt
                entry_cost = fee
                entry_capital_used = trade_val + fee

        # Exit execution at next bar open
        elif in_position and sig == 0 and o_px > 0:
            sell_px = o_px * (1.0 - slip_rate)
            gross_proceeds = shares * sell_px
            exit_fee = gross_proceeds * comm_rate
            net_proceeds = gross_proceeds - exit_fee
            pnl = net_proceeds - entry_capital_used
            ret_pct = safe_div(pnl, entry_capital_used, 0.0) * 100.0

            trades.append({
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date": dt.strftime("%Y-%m-%d"),
                "entry_price": round(entry_price_exec, 2),
                "exit_price": round(sell_px, 2),
                "quantity": round(shares, 4),
                "fees": round(entry_cost + exit_fee, 2),
                "net_pnl": round(pnl, 2),
                "return_pct": round(ret_pct, 2),
                "status": "Closed",
            })

            cash += net_proceeds
            shares = 0.0
            in_position = False
            entry_price_exec = 0.0
            entry_date = None
            entry_cost = 0.0
            entry_capital_used = 0.0

        # End-of-day mark-to-market equity
        strat_eq = cash + (shares * c_px)
        bh_eq = bh_shares * c_px
        equity_rows.append({
            "Date": dt,
            "Close": c_px,
            "Strategy_Equity": round(strat_eq, 2),
            "BuyHold_Equity": round(bh_eq, 2),
            "Position": 1 if in_position else 0,
        })

    # If still open at end of test, close at final close (mark-to-market liquidation)
    if in_position and len(df) > 0:
        last_dt = df.index[-1]
        sell_px = float(df["Close"].iloc[-1]) * (1.0 - slip_rate)
        gross_proceeds = shares * sell_px
        exit_fee = gross_proceeds * comm_rate
        net_proceeds = gross_proceeds - exit_fee
        pnl = net_proceeds - entry_capital_used
        ret_pct = safe_div(pnl, entry_capital_used, 0.0) * 100.0
        trades.append({
            "entry_date": entry_date.strftime("%Y-%m-%d"),
            "exit_date": last_dt.strftime("%Y-%m-%d"),
            "entry_price": round(entry_price_exec, 2),
            "exit_price": round(sell_px, 2),
            "quantity": round(shares, 4),
            "fees": round(entry_cost + exit_fee, 2),
            "net_pnl": round(pnl, 2),
            "return_pct": round(ret_pct, 2),
            "status": "Open (Closed at End)",
        })
        cash += net_proceeds
        equity_rows[-1]["Strategy_Equity"] = round(cash, 2)

    eq_df = pd.DataFrame(equity_rows)
    eq_df["Peak"] = eq_df["Strategy_Equity"].cummax()
    eq_df["Drawdown_Pct"] = ((eq_df["Strategy_Equity"] - eq_df["Peak"]) / eq_df["Peak"]) * 100.0

    trades_df = pd.DataFrame(trades)
    final_value = float(eq_df["Strategy_Equity"].iloc[-1])
    bh_final = float(eq_df["BuyHold_Equity"].iloc[-1])

    total_return_pct = safe_div(final_value - initial_capital, initial_capital, 0.0) * 100.0
    bh_return_pct = safe_div(bh_final - initial_capital, initial_capital, 0.0) * 100.0
    max_dd_pct = float(abs(eq_df["Drawdown_Pct"].min()))

    num_trades = len(trades_df)
    if num_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] < 0]
        win_rate = (len(wins) / num_trades) * 100.0
        gross_profit = float(wins["net_pnl"].sum())
        gross_loss = float(abs(losses["net_pnl"].sum()))
        if gross_loss > 0:
            profit_factor = round(gross_profit / gross_loss, 2)
        elif gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return {
        "ok": True,
        "strategy": strategy,
        "initial_capital": round(float(initial_capital), 2),
        "final_value": round(final_value, 2),
        "total_return_pct": round(total_return_pct, 2),
        "buyhold_final_value": round(bh_final, 2),
        "buyhold_return_pct": round(bh_return_pct, 2),
        "num_trades": int(num_trades),
        "win_rate": round(win_rate, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "profit_factor": profit_factor,
        "equity_curve": eq_df,
        "trades": trades_df,
        "start_date": df.index.min().strftime("%Y-%m-%d"),
        "end_date": df.index.max().strftime("%Y-%m-%d"),
    }

"""
Financial calculations module for TradingWithOm AI.

All trade P&L, risk-reward, journal analytics, portfolio valuation, and
position sizing formulas live here so every page reuses one single
verified source of truth.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning `default` when denominator is zero or NaN."""
    try:
        if denominator is None or np.isnan(denominator) or abs(float(denominator)) < 1e-12:
            return default
        result = float(numerator) / float(denominator)
        return default if (np.isnan(result) or np.isinf(result)) else result
    except Exception:
        return default


def calculate_trade_metrics(
    direction: str,
    entry_price: float,
    exit_price: float,
    quantity: float,
    stop_loss: float = 0.0,
    target: float = 0.0,
    charges: float = 0.0,
) -> Dict[str, object]:
    """
    Calculate all derived financial metrics for a single completed trade.

    Handles both Long and Short positions:
      - Long:  Gross P&L = (Exit - Entry) * Qty
      - Short: Gross P&L = (Entry - Exit) * Qty
      - Net P&L = Gross P&L - Brokerage & Charges
    """
    direction_norm = str(direction).strip().title()
    entry = float(entry_price)
    exit_p = float(exit_price)
    qty = float(quantity)
    sl = float(stop_loss or 0.0)
    tgt = float(target or 0.0)
    fee = float(charges or 0.0)

    if direction_norm == "Short":
        gross_pnl = (entry - exit_p) * qty
        risk_per_unit = (sl - entry) if sl > entry else 0.0
        reward_per_unit = (entry - tgt) if (tgt > 0 and tgt < entry) else 0.0
    else:
        direction_norm = "Long"
        gross_pnl = (exit_p - entry) * qty
        risk_per_unit = (entry - sl) if (sl > 0 and sl < entry) else 0.0
        reward_per_unit = (tgt - entry) if tgt > entry else 0.0

    net_pnl = gross_pnl - fee
    capital_used = entry * qty
    profit_pct = safe_div(net_pnl, capital_used, 0.0) * 100.0

    risk_amount = risk_per_unit * qty if risk_per_unit > 0 else 0.0
    planned_rr = safe_div(reward_per_unit, risk_per_unit, 0.0) if (risk_per_unit > 0 and reward_per_unit > 0) else 0.0
    realized_r = safe_div(net_pnl, risk_amount, 0.0) if risk_amount > 0 else 0.0

    if net_pnl > 1e-6:
        outcome = "Win"
    elif net_pnl < -1e-6:
        outcome = "Loss"
    else:
        outcome = "Breakeven"

    return {
        "gross_pnl": round(gross_pnl, 2),
        "net_pnl": round(net_pnl, 2),
        "risk_amount": round(risk_amount, 2),
        "planned_rr": round(planned_rr, 2),
        "realized_r": round(realized_r, 2),
        "profit_pct": round(profit_pct, 2),
        "outcome": outcome,
    }


def enrich_trades_df(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a trades DataFrame always has up-to-date derived financial columns.
    Safe on empty DataFrames.
    """
    if trades_df is None or trades_df.empty:
        return pd.DataFrame(columns=[
            "id", "trade_date", "instrument", "market_segment", "direction",
            "entry_price", "exit_price", "quantity", "stop_loss", "target",
            "charges", "strategy", "timeframe", "entry_reason", "exit_reason",
            "emotion", "mistakes", "notes", "is_demo",
            "gross_pnl", "net_pnl", "risk_amount", "planned_rr",
            "realized_r", "profit_pct", "outcome",
        ])

    df = trades_df.copy()
    numeric_cols = ["entry_price", "exit_price", "quantity", "stop_loss", "target", "charges"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    computed = df.apply(
        lambda r: calculate_trade_metrics(
            r.get("direction", "Long"),
            r.get("entry_price", 0.0),
            r.get("exit_price", 0.0),
            r.get("quantity", 0.0),
            r.get("stop_loss", 0.0),
            r.get("target", 0.0),
            r.get("charges", 0.0),
        ),
        axis=1,
    )
    computed_df = pd.DataFrame(list(computed), index=df.index)
    for col in computed_df.columns:
        df[col] = computed_df[col]

    if "trade_date" in df.columns:
        df["trade_date_dt"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df.sort_values(by=["trade_date_dt", "id"], ascending=[True, True], na_position="last").reset_index(drop=True)
    return df


def _longest_streaks(outcomes: List[str]) -> Tuple[int, int]:
    """Return (max_consecutive_wins, max_consecutive_losses)."""
    max_wins = max_losses = 0
    cur_wins = cur_losses = 0
    for outcome in outcomes:
        if outcome == "Win":
            cur_wins += 1
            cur_losses = 0
            max_wins = max(max_wins, cur_wins)
        elif outcome == "Loss":
            cur_losses += 1
            cur_wins = 0
            max_losses = max(max_losses, cur_losses)
        else:
            cur_wins = 0
            cur_losses = 0
    return max_wins, max_losses


def calculate_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """
    Calculate currency drawdown from cumulative equity peaks.
    Always non-positive (0.0 at new highs).
    """
    if equity_curve is None or equity_curve.empty:
        return pd.Series(dtype=float)
    running_peak = np.maximum.accumulate(np.maximum(equity_curve.values, 0.0))
    return pd.Series(equity_curve.values - running_peak, index=equity_curve.index)


def calculate_journal_analytics(trades_df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute comprehensive trading journal performance statistics.
    Handles empty datasets and zero denominators safely.
    """
    empty_metrics = {
        "total_trades": 0,
        "winning_trades": 0,
        "losing_trades": 0,
        "breakeven_trades": 0,
        "win_rate": 0.0,
        "loss_rate": 0.0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "net_profit": 0.0,
        "total_charges": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "profit_factor": 0.0,
        "expectancy": 0.0,
        "max_drawdown": 0.0,
        "largest_profit": 0.0,
        "largest_loss": 0.0,
        "max_win_streak": 0,
        "max_loss_streak": 0,
        "avg_realized_r": 0.0,
        "avg_planned_rr": 0.0,
    }
    if trades_df is None or trades_df.empty:
        return empty_metrics

    df = enrich_trades_df(trades_df)
    total = len(df)
    wins = df[df["outcome"] == "Win"]
    losses = df[df["outcome"] == "Loss"]
    breakevens = df[df["outcome"] == "Breakeven"]

    win_count = len(wins)
    loss_count = len(losses)
    be_count = len(breakevens)

    win_rate = safe_div(win_count, total, 0.0) * 100.0
    loss_rate = safe_div(loss_count, total, 0.0) * 100.0

    gross_profit = float(wins["net_pnl"].sum()) if win_count > 0 else 0.0
    gross_loss_abs = float(abs(losses["net_pnl"].sum())) if loss_count > 0 else 0.0
    net_profit = float(df["net_pnl"].sum())
    total_charges = float(df["charges"].sum())

    avg_win = safe_div(gross_profit, win_count, 0.0)
    avg_loss = safe_div(gross_loss_abs, loss_count, 0.0)

    # Profit factor = Gross Profit / |Gross Loss|. Return inf if profitable with zero losses.
    if gross_loss_abs > 0:
        profit_factor = gross_profit / gross_loss_abs
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    # Trading expectancy per trade = (Win% * AvgWin) - (Loss% * AvgLoss)
    expectancy = ((win_count / total) * avg_win) - ((loss_count / total) * avg_loss)

    cum_pnl = df["net_pnl"].cumsum()
    dd_series = calculate_drawdown_series(cum_pnl)
    max_drawdown = float(abs(dd_series.min())) if not dd_series.empty else 0.0

    largest_profit = float(df["net_pnl"].max()) if total > 0 else 0.0
    largest_loss = float(df["net_pnl"].min()) if total > 0 else 0.0
    if largest_profit < 0:
        largest_profit = 0.0
    if largest_loss > 0:
        largest_loss = 0.0

    max_win_streak, max_loss_streak = _longest_streaks(df["outcome"].tolist())
    valid_r = df.loc[df["risk_amount"] > 0, "realized_r"]
    valid_rr = df.loc[df["planned_rr"] > 0, "planned_rr"]

    return {
        "total_trades": int(total),
        "winning_trades": int(win_count),
        "losing_trades": int(loss_count),
        "breakeven_trades": int(be_count),
        "win_rate": round(win_rate, 2),
        "loss_rate": round(loss_rate, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss_abs, 2),
        "net_profit": round(net_profit, 2),
        "total_charges": round(total_charges, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else float("inf"),
        "expectancy": round(expectancy, 2),
        "max_drawdown": round(max_drawdown, 2),
        "largest_profit": round(largest_profit, 2),
        "largest_loss": round(largest_loss, 2),
        "max_win_streak": int(max_win_streak),
        "max_loss_streak": int(max_loss_streak),
        "avg_realized_r": round(float(valid_r.mean()), 2) if not valid_r.empty else 0.0,
        "avg_planned_rr": round(float(valid_rr.mean()), 2) if not valid_rr.empty else 0.0,
    }


def calculate_risk_position(
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    target_price: float,
    direction: str = "Long",
) -> Dict[str, object]:
    """
    Validate and compute position sizing, risk-reward ratio, max loss, and potential profit.

    Returns a dictionary containing `valid: bool` and `error: Optional[str]`.
    """
    direction_norm = str(direction).strip().title()
    if capital <= 0:
        return {"valid": False, "error": "Trading capital must be greater than zero."}
    if risk_pct <= 0 or risk_pct > 100:
        return {"valid": False, "error": "Risk percentage must be between 0% and 100%."}
    if entry_price <= 0 or stop_loss <= 0 or target_price <= 0:
        return {"valid": False, "error": "Entry, stop loss, and target prices must all be greater than zero."}

    if direction_norm == "Long":
        if stop_loss >= entry_price:
            return {"valid": False, "error": "For a Long trade, Stop Loss must be strictly BELOW Entry Price."}
        if target_price <= entry_price:
            return {"valid": False, "error": "For a Long trade, Target Price must be strictly ABOVE Entry Price."}
        risk_per_share = entry_price - stop_loss
        reward_per_share = target_price - entry_price
    else:
        direction_norm = "Short"
        if stop_loss <= entry_price:
            return {"valid": False, "error": "For a Short trade, Stop Loss must be strictly ABOVE Entry Price."}
        if target_price >= entry_price:
            return {"valid": False, "error": "For a Short trade, Target Price must be strictly BELOW Entry Price."}
        risk_per_share = stop_loss - entry_price
        reward_per_share = entry_price - target_price

    max_risk_budget = capital * (risk_pct / 100.0)
    exact_qty = safe_div(max_risk_budget, risk_per_share, 0.0)
    position_size = int(np.floor(exact_qty))
    capital_required = position_size * entry_price
    max_loss = position_size * risk_per_share
    potential_profit = position_size * reward_per_share
    rr_ratio = safe_div(reward_per_share, risk_per_share, 0.0)
    breakeven_win_rate = safe_div(1.0, 1.0 + rr_ratio, 0.0) * 100.0
    capital_usage_pct = safe_div(capital_required, capital, 0.0) * 100.0
    sl_distance_pct = safe_div(risk_per_share, entry_price, 0.0) * 100.0
    tgt_distance_pct = safe_div(reward_per_share, entry_price, 0.0) * 100.0

    return {
        "valid": True,
        "error": None,
        "direction": direction_norm,
        "risk_budget": round(max_risk_budget, 2),
        "risk_per_share": round(risk_per_share, 2),
        "reward_per_share": round(reward_per_share, 2),
        "position_size": position_size,
        "exact_qty": round(exact_qty, 4),
        "capital_required": round(capital_required, 2),
        "capital_usage_pct": round(capital_usage_pct, 2),
        "max_loss": round(max_loss, 2),
        "potential_profit": round(potential_profit, 2),
        "rr_ratio": round(rr_ratio, 2),
        "breakeven_win_rate": round(breakeven_win_rate, 2),
        "sl_distance_pct": round(sl_distance_pct, 2),
        "tgt_distance_pct": round(tgt_distance_pct, 2),
        "exceeds_capital": capital_required > capital,
    }


def calculate_portfolio_metrics(
    holdings_df: pd.DataFrame,
    price_map: Dict[str, float],
    currency_map: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    Calculate per-holding valuation and currency-separated portfolio totals.

    Different currencies (e.g., INR vs USD) are strictly kept separate
    so totals are never distorted by missing exchange rates.
    """
    currency_map = currency_map or {}
    if holdings_df is None or holdings_df.empty:
        return pd.DataFrame(), {}

    rows = []
    for _, row in holdings_df.iterrows():
        sym = str(row["symbol"]).upper().strip()
        qty = float(row["quantity"])
        avg_buy = float(row["avg_buy_price"])
        cur = str(row.get("currency") or currency_map.get(sym, "USD" if not sym.endswith((".NS", ".BO")) and not sym.startswith("^") else "INR")).upper()
        cur_price = price_map.get(sym)
        if cur_price is None or np.isnan(cur_price) or cur_price <= 0:
            cur_price = avg_buy
            price_available = False
        else:
            price_available = True

        invested = avg_buy * qty
        market_val = cur_price * qty
        unrealized_pnl = market_val - invested
        return_pct = safe_div(unrealized_pnl, invested, 0.0) * 100.0

        rows.append({
            "id": row.get("id"),
            "symbol": sym,
            "purchase_date": row.get("purchase_date", ""),
            "currency": cur,
            "quantity": qty,
            "avg_buy_price": round(avg_buy, 2),
            "current_price": round(float(cur_price), 2),
            "invested": round(invested, 2),
            "market_value": round(market_val, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "return_pct": round(return_pct, 2),
            "price_available": price_available,
            "is_demo": int(row.get("is_demo", 0)),
        })

    result_df = pd.DataFrame(rows)
    totals_by_currency: Dict[str, Dict[str, float]] = {}

    for cur, grp in result_df.groupby("currency"):
        inv = float(grp["invested"].sum())
        mv = float(grp["market_value"].sum())
        upnl = mv - inv
        ret_pct = safe_div(upnl, inv, 0.0) * 100.0
        totals_by_currency[cur] = {
            "invested": round(inv, 2),
            "market_value": round(mv, 2),
            "unrealized_pnl": round(upnl, 2),
            "return_pct": round(ret_pct, 2),
            "holdings_count": int(len(grp)),
        }
        # Allocation percentage within each currency bucket
        result_df.loc[result_df["currency"] == cur, "allocation_pct"] = (
            grp["market_value"].apply(lambda v: round(safe_div(v, mv, 0.0) * 100.0, 2))
        )

    return result_df, totals_by_currency

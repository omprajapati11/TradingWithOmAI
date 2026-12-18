"""
Deterministic demonstration dataset generator for TradingWithOm AI.

Creates:
  - 50 realistic synthetic trades (fixed random seed)
  - 5 sample portfolio holdings
  - 10 sample watchlist instruments
  - Offline demo OHLCV CSV dataset covering all tracked instruments
    so the app stays fully usable even without internet access.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DEMO_MARKET_CSV,
    DEMO_TRADES_CSV,
    MARKET_INSTRUMENTS,
    RANDOM_SEED,
)
from utils.database import (
    add_holding,
    add_trade,
    add_watchlist_item,
    clear_demo_records,
    get_holdings,
    get_trades,
    get_watchlist,
    set_preference,
)


def _infer_currency(symbol: str) -> str:
    if symbol.endswith((".NS", ".BO")) or symbol.startswith("^"):
        return "INR"
    return "USD"


def generate_demo_trades(seed: int = RANDOM_SEED, count: int = 50) -> pd.DataFrame:
    """Generate 50 realistic, reproducible synthetic trades across Indian stocks & indices."""
    rng = np.random.default_rng(seed)
    instruments = [
        ("RELIANCE.NS", "Equity (NSE/BSE)", 2850.0, 42.0),
        ("TCS.NS", "Equity (NSE/BSE)", 3920.0, 58.0),
        ("INFY.NS", "Equity (NSE/BSE)", 1640.0, 28.0),
        ("HDFCBANK.NS", "Equity (NSE/BSE)", 1580.0, 25.0),
        ("ICICIBANK.NS", "Equity (NSE/BSE)", 1140.0, 20.0),
        ("SBIN.NS", "Equity (NSE/BSE)", 790.0, 16.0),
        ("ITC.NS", "Equity (NSE/BSE)", 445.0, 8.0),
        ("NIFTY FUT", "Index F&O", 23800.0, 180.0),
        ("BANKNIFTY FUT", "Index F&O", 50900.0, 420.0),
    ]
    strategies = [
        ("Breakout", 0.64),
        ("Support and Resistance", 0.58),
        ("Liquidity Sweep", 0.55),
        ("Fair Value Gap", 0.52),
        ("Order Block", 0.50),
        ("Swing Trading", 0.60),
        ("Intraday", 0.44),
        ("Scalping", 0.39),
    ]
    timeframes = ["5m", "15m", "30m", "1H", "4H", "1D"]
    emotions_win = ["Confident", "Neutral", "Confident", "Neutral", "Fear"]
    emotions_loss = ["FOMO", "Revenge Trading", "Greed", "Fear", "Neutral", "Confident"]
    mistakes_loss = [
        "Chased Price / FOMO",
        "No Stop Loss",
        "Moved Stop Loss",
        "Entered Early",
        "Over-leveraged / Oversized",
        "Revenge Trade",
        "Ignored Setup Rules",
        "Overtrading",
    ]

    end_date = datetime(2026, 12, 16)
    start_date = end_date - timedelta(days=165)
    business_days = pd.bdate_range(start_date, end_date).tolist()
    chosen_dates = sorted(rng.choice(business_days, size=count, replace=True))

    rows: List[Dict] = []
    for i in range(count):
        inst_name, segment, base_price, vol_step = instruments[int(rng.integers(0, len(instruments)))]
        strat, base_win_prob = strategies[int(rng.integers(0, len(strategies)))]
        direction = "Long" if rng.random() < 0.62 else "Short"
        tf = timeframes[int(rng.integers(0, len(timeframes)))]

        entry = round(float(base_price * rng.uniform(0.92, 1.09)), 2)
        risk_pts = round(float(vol_step * rng.uniform(0.6, 1.5)), 2)
        rr_target = round(float(rng.uniform(1.6, 2.8)), 2)

        if direction == "Long":
            sl = round(entry - risk_pts, 2)
            target = round(entry + risk_pts * rr_target, 2)
        else:
            sl = round(entry + risk_pts, 2)
            target = round(entry - risk_pts * rr_target, 2)

        # Slightly tie emotional mistakes to worse outcomes for realistic rule-based insights
        is_fomo_or_revenge = rng.random() < 0.24
        win_prob = base_win_prob - (0.28 if is_fomo_or_revenge else 0.0)
        is_win = rng.random() < max(0.15, min(0.82, win_prob))

        if is_win:
            r_mult = float(rng.uniform(0.8, rr_target + 0.35))
            emotion = emotions_win[int(rng.integers(0, len(emotions_win)))]
            mistake = "None" if rng.random() < 0.85 else "Exited Too Early"
            entry_reason = f"Clean {strat} trigger on {tf} with volume confirmation."
            exit_reason = "Target zone reached / trailed stop hit in profit."
        else:
            # Occasional oversized loss when mistake is No Stop Loss / Moved Stop Loss
            if is_fomo_or_revenge:
                emotion = "FOMO" if rng.random() < 0.55 else "Revenge Trading"
                mistake = mistakes_loss[int(rng.integers(0, len(mistakes_loss)))]
                r_mult = -float(rng.uniform(0.95, 1.65))
                entry_reason = f"Impulsive entry away from {strat} level."
                exit_reason = "Stopped out after adverse momentum."
            else:
                emotion = emotions_loss[int(rng.integers(2, len(emotions_loss)))]
                mistake = "None" if rng.random() < 0.4 else mistakes_loss[int(rng.integers(0, len(mistakes_loss)))]
                r_mult = -float(rng.uniform(0.65, 1.15))
                entry_reason = f"Attempted {strat} setup on {tf}."
                exit_reason = "Stop loss triggered."

        if direction == "Long":
            exit_price = round(max(1.0, entry + r_mult * risk_pts), 2)
        else:
            exit_price = round(max(1.0, entry - r_mult * risk_pts), 2)

        # Keep index futures quantity small (lot-like) and equity qty reasonable
        if "FUT" in inst_name:
            qty = int(rng.choice([10, 15, 25]))
            # Deliberately leave a few trades without stop loss to demonstrate review engine
            if mistake == "No Stop Loss":
                sl = 0.0
        else:
            target_risk_amt = float(rng.uniform(800, 2400))
            if mistake == "Over-leveraged / Oversized":
                target_risk_amt *= 2.4
            qty = max(1, int(round(target_risk_amt / max(risk_pts, 1.0))))
            if mistake == "No Stop Loss":
                sl = 0.0

        charges = round(float(max(20.0, (entry + exit_price) * qty * 0.0005)), 2)

        rows.append({
            "trade_date": pd.Timestamp(chosen_dates[i]).strftime("%Y-%m-%d"),
            "instrument": inst_name,
            "market_segment": segment,
            "direction": direction,
            "entry_price": entry,
            "exit_price": exit_price,
            "quantity": qty,
            "stop_loss": sl,
            "target": target,
            "charges": charges,
            "strategy": strat,
            "timeframe": tf,
            "entry_reason": entry_reason,
            "exit_reason": exit_reason,
            "emotion": emotion,
            "mistakes": mistake,
            "notes": f"[DEMO] Synthetic {strat} sample trade #{i + 1} for internship showcase.",
            "is_demo": 1,
        })

    return pd.DataFrame(rows)


def get_demo_holdings() -> List[Dict]:
    """5 realistic Indian equity sample portfolio holdings."""
    return [
        {"symbol": "RELIANCE.NS", "purchase_date": "2026-04-10", "avg_buy_price": 2740.0, "quantity": 12, "currency": "INR", "is_demo": 1},
        {"symbol": "TCS.NS", "purchase_date": "2026-05-18", "avg_buy_price": 3780.0, "quantity": 8, "currency": "INR", "is_demo": 1},
        {"symbol": "INFY.NS", "purchase_date": "2026-06-22", "avg_buy_price": 1525.0, "quantity": 20, "currency": "INR", "is_demo": 1},
        {"symbol": "HDFCBANK.NS", "purchase_date": "2026-07-14", "avg_buy_price": 1595.0, "quantity": 18, "currency": "INR", "is_demo": 1},
        {"symbol": "ICICIBANK.NS", "purchase_date": "2026-08-05", "avg_buy_price": 1120.0, "quantity": 25, "currency": "INR", "is_demo": 1},
    ]


def get_demo_watchlist() -> List[Dict]:
    """10 sample watchlist instruments covering indices, NSE stocks, crypto & commodity."""
    chosen = [
        "^NSEI", "^NSEBANK", "RELIANCE.NS", "TCS.NS", "INFY.NS",
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "BTC-USD", "GC=F",
    ]
    meta = {m["symbol"]: m for m in MARKET_INSTRUMENTS}
    return [
        {
            "symbol": sym,
            "display_name": meta[sym]["name"],
            "currency": meta[sym]["currency"],
            "is_demo": 1,
        }
        for sym in chosen
    ]


def generate_demo_market_csv(path: str = DEMO_MARKET_CSV, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate realistic offline OHLCV daily historical data (~2 years / 520 sessions)
    for all 12 tracked instruments using geometric Brownian motion with a fixed seed.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(seed)

    base_specs = {
        "^NSEI": (21800.0, 0.00045, 0.0095, 280_000_000),
        "^NSEBANK": (46800.0, 0.00042, 0.0115, 190_000_000),
        "^BSESN": (72100.0, 0.00044, 0.0092, 16_000_000),
        "RELIANCE.NS": (2620.0, 0.00050, 0.0145, 6_800_000),
        "TCS.NS": (3680.0, 0.00038, 0.0130, 2_400_000),
        "INFY.NS": (1490.0, 0.00040, 0.0148, 7_200_000),
        "HDFCBANK.NS": (1510.0, 0.00035, 0.0132, 14_500_000),
        "ICICIBANK.NS": (1040.0, 0.00055, 0.0138, 13_200_000),
        "SBIN.NS": (690.0, 0.00062, 0.0175, 16_800_000),
        "ITC.NS": (420.0, 0.00032, 0.0112, 11_400_000),
        "BTC-USD": (54000.0, 0.00110, 0.0310, 28_500_000_000),
        "GC=F": (2140.0, 0.00052, 0.0102, 165_000),
    }

    dates = pd.bdate_range(end=datetime(2026, 12, 18), periods=520)
    frames: List[pd.DataFrame] = []

    for item in MARKET_INSTRUMENTS:
        sym = item["symbol"]
        start_px, drift, vol, avg_vol = base_specs.get(sym, (1000.0, 0.0003, 0.015, 1_000_000))
        shocks = rng.normal(drift, vol, size=len(dates))
        closes = start_px * np.exp(np.cumsum(shocks))
        opens = np.roll(closes, 1) * (1.0 + rng.normal(0.0, vol * 0.28, size=len(dates)))
        opens[0] = start_px * 0.997
        intraday_spread = np.abs(rng.normal(0.0, vol * 0.65, size=len(dates)))
        highs = np.maximum(opens, closes) * (1.0 + intraday_spread)
        lows = np.minimum(opens, closes) * np.maximum(0.85, 1.0 - intraday_spread)
        volumes = np.maximum(1000, (avg_vol * rng.lognormal(0.0, 0.35, size=len(dates))).astype(np.int64))

        frame = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Symbol": sym,
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": volumes,
        })
        frames.append(frame)

    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_csv(path, index=False)
    return full_df


def ensure_demo_csv_files() -> None:
    """Create `data/demo_market.csv` and `data/demo_trades.csv` on disk if missing."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DEMO_MARKET_CSV):
        generate_demo_market_csv(DEMO_MARKET_CSV)
    if not os.path.exists(DEMO_TRADES_CSV):
        df = generate_demo_trades()
        df.to_csv(DEMO_TRADES_CSV, index=False)


def seed_demo_data(db_path: str, reset: bool = False) -> None:
    """
    Seed demo trades, holdings, and watchlist into SQLite.
    When `reset=True`, removes existing demo records first and re-inserts fresh ones.
    """
    ensure_demo_csv_files()
    if reset:
        clear_demo_records(db_path)

    existing_trades = get_trades(db_path)
    existing_holdings = get_holdings(db_path)
    existing_watch = get_watchlist(db_path)

    if reset or (existing_trades.empty and existing_holdings.empty and existing_watch.empty):
        if existing_trades[existing_trades["is_demo"] == 1].empty if not existing_trades.empty else True:
            demo_trades = pd.read_csv(DEMO_TRADES_CSV) if os.path.exists(DEMO_TRADES_CSV) else generate_demo_trades()
            for _, row in demo_trades.iterrows():
                add_trade(db_path, row.to_dict())

        if existing_holdings[existing_holdings["is_demo"] == 1].empty if not existing_holdings.empty else True:
            for h in get_demo_holdings():
                add_holding(
                    db_path,
                    symbol=h["symbol"],
                    purchase_date=h["purchase_date"],
                    avg_buy_price=h["avg_buy_price"],
                    quantity=h["quantity"],
                    currency=h["currency"],
                    is_demo=1,
                )

        if existing_watch.empty or reset:
            for w in get_demo_watchlist():
                add_watchlist_item(
                    db_path,
                    symbol=w["symbol"],
                    display_name=w["display_name"],
                    currency=w["currency"],
                    is_demo=1,
                )

        set_preference(db_path, "demo_mode", "1")

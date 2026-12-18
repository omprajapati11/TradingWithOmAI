"""
Market data fetching layer for TradingWithOm AI.

Uses `yfinance` for delayed/latest available market data with caching,
graceful error handling, and automatic fallback to the offline demo CSV
dataset when live fetching fails or offline mode is enabled.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from config import DEMO_MARKET_CSV, MARKET_INSTRUMENTS, SYMBOL_CURRENCY_MAP, SYMBOL_NAME_MAP
from utils.demo_data import ensure_demo_csv_files


def infer_currency(symbol: str) -> str:
    """Infer currency code (INR/USD) from symbol convention."""
    sym = str(symbol).upper().strip()
    if sym in SYMBOL_CURRENCY_MAP:
        return SYMBOL_CURRENCY_MAP[sym]
    if sym.endswith((".NS", ".BO")) or sym.startswith("^"):
        return "INR"
    return "USD"


def get_display_name(symbol: str) -> str:
    sym = str(symbol).upper().strip()
    return SYMBOL_NAME_MAP.get(sym, sym)


@st.cache_data(ttl=3600, show_spinner=False)
def load_offline_market_csv() -> pd.DataFrame:
    """Load the local offline demo market CSV dataset."""
    ensure_demo_csv_files()
    if not os.path.exists(DEMO_MARKET_CSV):
        return pd.DataFrame()
    df = pd.read_csv(DEMO_MARKET_CSV)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def _slice_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Filter an OHLCV DataFrame to approximate yfinance period strings."""
    if df.empty:
        return df
    period_days = {
        "1mo": 32,
        "3mo": 95,
        "6mo": 185,
        "1y": 366,
        "2y": 735,
        "5y": 1830,
    }
    days = period_days.get(period, 366)
    cutoff = df.index.max() - pd.Timedelta(days=days)
    sliced = df[df.index >= cutoff]
    return sliced if not sliced.empty else df


def get_offline_symbol_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Return offline demo OHLCV DataFrame for a symbol, or empty DataFrame if absent."""
    df_all = load_offline_market_csv()
    if df_all.empty:
        return pd.DataFrame()
    sym = symbol.strip().upper()
    sub = df_all[df_all["Symbol"].str.upper() == sym].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.sort_values("Date").set_index("Date")
    sub = sub[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return _slice_period(sub, period)


def _clean_yf_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output (handles MultiIndex columns in newer versions)."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    # Remove duplicate column names if any
    out = out.loc[:, ~out.columns.duplicated()]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in out.columns for col in ["Open", "High", "Low", "Close"]):
        return pd.DataFrame()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out = out[needed].copy()
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    out["Volume"] = out["Volume"].fillna(0.0)
    return out


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_yfinance_cached(symbol: str, period: str = "1y") -> Tuple[pd.DataFrame, Optional[str]]:
    """Fetch OHLCV data from Yahoo Finance via yfinance with caching (15 min TTL)."""
    try:
        import yfinance as yf
        raw = yf.download(
            tickers=symbol,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=10,
        )
        cleaned = _clean_yf_dataframe(raw)
        if cleaned.empty:
            return pd.DataFrame(), f"No historical data returned by Yahoo Finance for '{symbol}'."
        return cleaned, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def fetch_stock_history(
    symbol: str,
    period: str = "1y",
    prefer_offline: bool = False,
) -> Dict[str, object]:
    """
    Fetch historical daily OHLCV data for a symbol with automatic fallback.

    Returns dict:
      - data: DataFrame (DatetimeIndex, Open, High, Low, Close, Volume)
      - source: 'yfinance (Delayed)' | 'Offline Demo CSV' | 'Unavailable'
      - is_demo: bool
      - last_timestamp: str
      - error: Optional[str]
    """
    sym = str(symbol).strip().upper()
    if not sym:
        return {
            "data": pd.DataFrame(),
            "source": "Unavailable",
            "is_demo": False,
            "last_timestamp": "N/A",
            "error": "Please enter a valid stock ticker symbol.",
        }

    if not prefer_offline:
        yf_df, yf_err = _fetch_yfinance_cached(sym, period)
        if not yf_df.empty:
            last_dt = yf_df.index.max().strftime("%Y-%m-%d")
            return {
                "data": yf_df,
                "source": "yfinance (Latest Available / Delayed)",
                "is_demo": False,
                "last_timestamp": last_dt,
                "error": None,
            }
    else:
        yf_err = "Offline demo mode enabled."

    # Fallback to offline demo CSV dataset
    offline_df = get_offline_symbol_history(sym, period)
    if not offline_df.empty:
        last_dt = offline_df.index.max().strftime("%Y-%m-%d")
        return {
            "data": offline_df,
            "source": "Offline Demo CSV Dataset",
            "is_demo": True,
            "last_timestamp": last_dt,
            "error": None if prefer_offline else f"Live data unavailable ({yf_err}). Showing offline demonstration data.",
        }

    return {
        "data": pd.DataFrame(),
        "source": "Unavailable",
        "is_demo": False,
        "last_timestamp": "N/A",
        "error": f"Could not load market data for '{sym}'. {yf_err or 'Check ticker symbol (e.g., RELIANCE.NS, AAPL, BTC-USD).'}",
    }


def fetch_market_snapshot(
    symbols: Optional[List[str]] = None,
    prefer_offline: bool = False,
) -> Tuple[pd.DataFrame, str, bool, str]:
    """
    Build a latest-available snapshot table for the tracked market universe.

    Returns (snapshot_df, data_source, is_demo, latest_timestamp).
    """
    if symbols is None:
        symbols = [item["symbol"] for item in MARKET_INSTRUMENTS]

    meta_map = {item["symbol"]: item for item in MARKET_INSTRUMENTS}
    rows = []
    any_live = False
    any_demo = False
    latest_dates: List[str] = []

    for sym in symbols:
        res = fetch_stock_history(sym, period="1mo", prefer_offline=prefer_offline)
        df = res["data"]
        if df is None or df.empty:
            continue

        if res["is_demo"]:
            any_demo = True
        else:
            any_live = True

        latest_dates.append(str(res["last_timestamp"]))
        last_row = df.iloc[-1]
        prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else float(last_row["Open"])
        last_price = float(last_row["Close"])
        change = last_price - prev_close
        change_pct = (change / prev_close * 100.0) if prev_close > 0 else 0.0

        meta = meta_map.get(sym, {})
        rows.append({
            "symbol": sym,
            "name": meta.get("name", get_display_name(sym)),
            "category": meta.get("category", "Equity"),
            "currency": meta.get("currency", infer_currency(sym)),
            "price": round(last_price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
            "day_high": round(float(last_row["High"]), 2),
            "day_low": round(float(last_row["Low"]), 2),
            "volume": int(float(last_row["Volume"])),
            "last_date": str(res["last_timestamp"]),
            "source": "Demo CSV" if res["is_demo"] else "yfinance",
            "sparkline": df["Close"].tail(20).round(2).tolist(),
        })

    snap_df = pd.DataFrame(rows)
    if any_live and any_demo:
        source_label = "Mixed: yfinance + Offline Demo CSV"
    elif any_live:
        source_label = "yfinance (Latest Available / Delayed)"
    elif any_demo:
        source_label = "Offline Demo CSV Dataset"
    else:
        source_label = "Unavailable"

    latest_ts = max(latest_dates) if latest_dates else datetime.now().strftime("%Y-%m-%d")
    return snap_df, source_label, (any_demo and not any_live), latest_ts


def get_price_map(symbols: List[str], prefer_offline: bool = False) -> Tuple[Dict[str, float], bool]:
    """Return {symbol: latest_close_price} and whether any fallback demo data was used."""
    prices: Dict[str, float] = {}
    used_demo = False
    for sym in sorted(set(s.strip().upper() for s in symbols if s)):
        res = fetch_stock_history(sym, period="1mo", prefer_offline=prefer_offline)
        df = res["data"]
        if df is not None and not df.empty:
            prices[sym] = float(df["Close"].iloc[-1])
            if res["is_demo"]:
                used_demo = True
    return prices, used_demo

"""
Technical indicator calculations for TradingWithOm AI.

Uses clean, vectorized Pandas & NumPy formulas without requiring TA-Lib
or other native C dependencies (Windows + Streamlit Cloud friendly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


INDICATOR_EXPLANATIONS = {
    "EMA 9 / 21 / 50 / 200": (
        "Exponential Moving Averages give more weight to recent prices. "
        "EMA 9 & 21 track short-term momentum, EMA 50 tracks medium-term trend, "
        "and EMA 200 separates long-term bullish vs bearish regimes."
    ),
    "RSI (14)": (
        "Relative Strength Index measures momentum on a 0–100 scale over 14 periods. "
        "Readings above 70 often signal overbought conditions; readings below 30 often "
        "signal oversold conditions (though strong trends can stay extreme)."
    ),
    "MACD (12, 26, 9)": (
        "Moving Average Convergence Divergence compares EMA 12 and EMA 26. "
        "Crossovers above the 9-period signal line indicate strengthening upward momentum, "
        "while crossovers below indicate weakening momentum."
    ),
    "Bollinger Bands (20, 2)": (
        "Plots a 20-period simple moving average with upper and lower bands at ±2 standard "
        "deviations. Narrow bands suggest low volatility ('squeeze'); price touching outer "
        "bands shows stretched moves relative to recent volatility."
    ),
    "Support & Resistance": (
        "Rolling 20-period lows and highs highlight recent price zones where buyers (support) "
        "or sellers (resistance) have historically stepped in."
    ),
    "Annualized Volatility": (
        "Standard deviation of daily returns multiplied by sqrt(252 trading days). "
        "Higher values indicate larger typical price swings and higher risk."
    ),
}


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Compute Exponential Moving Average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_sma(series: pd.Series, window: int) -> pd.Series:
    """Compute Simple Moving Average."""
    return series.rolling(window=window, min_periods=window).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle pure-gain windows (avg_loss == 0) safely
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, Signal line, and Histogram."""
    ema_fast = series.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = series.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    series: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Middle, Upper, and Lower bands."""
    middle = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    upper = middle + (std * num_std)
    lower = middle - (std * num_std)
    return upper, middle, lower


def add_all_indicators(df: pd.DataFrame, sr_window: int = 20) -> pd.DataFrame:
    """
    Append technical indicators to an OHLCV DataFrame.
    Expects columns: Open, High, Low, Close, Volume.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    close = out["Close"].astype(float)

    out["EMA_9"] = compute_ema(close, 9)
    out["EMA_21"] = compute_ema(close, 21)
    out["EMA_50"] = compute_ema(close, 50)
    out["EMA_200"] = compute_ema(close, 200)

    out["RSI_14"] = compute_rsi(close, 14)

    macd_line, signal_line, hist = compute_macd(close, 12, 26, 9)
    out["MACD"] = macd_line
    out["MACD_Signal"] = signal_line
    out["MACD_Hist"] = hist

    bb_upper, bb_mid, bb_lower = compute_bollinger_bands(close, 20, 2.0)
    out["BB_Upper"] = bb_upper
    out["BB_Middle"] = bb_mid
    out["BB_Lower"] = bb_lower

    out["Daily_Return"] = close.pct_change()
    out["Volatility_20d"] = out["Daily_Return"].rolling(20).std() * np.sqrt(252) * 100.0

    # Shifted by 1 bar so support/resistance levels represent *prior* price structure
    out["Support"] = out["Low"].astype(float).rolling(window=sr_window, min_periods=5).min().shift(1)
    out["Resistance"] = out["High"].astype(float).rolling(window=sr_window, min_periods=5).max().shift(1)

    return out


def compute_summary_stats(df: pd.DataFrame) -> dict:
    """Return high-level return, volatility, and range metrics for Stock Analysis."""
    if df is None or df.empty or len(df) < 2:
        return {
            "latest_close": 0.0,
            "period_return_pct": 0.0,
            "annualized_vol_pct": 0.0,
            "period_high": 0.0,
            "period_low": 0.0,
            "avg_daily_return_pct": 0.0,
            "avg_volume": 0.0,
            "latest_rsi": None,
            "latest_macd": None,
        }

    close = df["Close"].astype(float)
    returns = close.pct_change().dropna()
    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])
    period_ret = ((last_close - first_close) / first_close * 100.0) if first_close > 0 else 0.0
    ann_vol = float(returns.std() * np.sqrt(252) * 100.0) if len(returns) > 1 else 0.0
    avg_ret = float(returns.mean() * 100.0) if len(returns) > 0 else 0.0

    latest_rsi = float(df["RSI_14"].dropna().iloc[-1]) if "RSI_14" in df and df["RSI_14"].notna().any() else None
    latest_macd = float(df["MACD"].dropna().iloc[-1]) if "MACD" in df and df["MACD"].notna().any() else None

    return {
        "latest_close": round(last_close, 2),
        "period_return_pct": round(period_ret, 2),
        "annualized_vol_pct": round(ann_vol, 2),
        "period_high": round(float(df["High"].max()), 2),
        "period_low": round(float(df["Low"].min()), 2),
        "avg_daily_return_pct": round(avg_ret, 3),
        "avg_volume": round(float(df["Volume"].mean()), 0) if "Volume" in df else 0.0,
        "latest_rsi": round(latest_rsi, 2) if latest_rsi is not None else None,
        "latest_macd": round(latest_macd, 2) if latest_macd is not None else None,
    }

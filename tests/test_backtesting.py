"""
Unit tests for the look-ahead-free strategy backtesting engine.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.backtest_engine import run_backtest


def _make_synthetic_ohlcv(n: int = 220, trend: float = 0.0012, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-18", periods=n)
    # Create alternating cycles so crossovers & RSI signals definitely fire
    wave = np.sin(np.linspace(0, 14, n)) * 0.02
    rets = trend + wave + rng.normal(0, 0.008, n)
    close = 1000.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0, 0.002, n))
    open_[0] = 1000.0
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.integers(100000, 500000, size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_ema_crossover_backtest_runs():
    df = _make_synthetic_ohlcv()
    res = run_backtest(
        df,
        strategy="EMA 9 and EMA 21 Crossover",
        initial_capital=100000.0,
        commission_pct=0.05,
        slippage_pct=0.05,
        params={"fast_period": 9, "slow_period": 21},
    )
    assert res["ok"] is True
    assert res["final_value"] > 0
    assert res["num_trades"] >= 1
    assert len(res["equity_curve"]) == len(df)
    assert res["max_drawdown_pct"] >= 0.0


def test_rsi_mean_reversion_backtest_runs():
    df = _make_synthetic_ohlcv(n=250, trend=0.0005, seed=7)
    res = run_backtest(
        df,
        strategy="RSI Mean Reversion",
        initial_capital=50000.0,
        commission_pct=0.05,
        slippage_pct=0.05,
        params={"rsi_period": 14, "oversold": 35.0, "overbought": 65.0},
    )
    assert res["ok"] is True
    assert res["final_value"] > 0
    assert "BuyHold_Equity" in res["equity_curve"].columns


def test_ma_crossover_and_insufficient_data():
    df = _make_synthetic_ohlcv()
    res = run_backtest(
        df,
        strategy="Moving Average Crossover",
        initial_capital=100000.0,
        params={"fast_period": 10, "slow_period": 30},
    )
    assert res["ok"] is True
    assert res["num_trades"] >= 1

    # Short data gracefully rejected
    short_res = run_backtest(df.head(15), strategy="EMA 9 and EMA 21 Crossover")
    assert short_res["ok"] is False


def test_costs_reduce_returns():
    df = _make_synthetic_ohlcv()
    no_cost = run_backtest(df, "EMA 9 and EMA 21 Crossover", 100000.0, commission_pct=0.0, slippage_pct=0.0)
    with_cost = run_backtest(df, "EMA 9 and EMA 21 Crossover", 100000.0, commission_pct=0.25, slippage_pct=0.25)
    assert with_cost["final_value"] < no_cost["final_value"]

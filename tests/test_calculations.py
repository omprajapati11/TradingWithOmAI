"""
Unit tests for financial calculations, database CRUD, CSV import,
visitor session isolation, demo data seeding, ML pipeline, and trade review.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.trade_review import generate_rule_based_insights
from utils.calculations import (
    calculate_journal_analytics,
    calculate_portfolio_metrics,
    calculate_risk_position,
    calculate_trade_metrics,
    enrich_trades_df,
)
from utils.database import (
    add_holding,
    add_trade,
    add_watchlist_item,
    delete_holding,
    delete_trade,
    get_db_path,
    get_holdings,
    get_trades,
    get_watchlist,
    import_trades_csv,
    init_db,
    remove_watchlist_item,
    update_holding,
    update_trade,
)
from utils.demo_data import generate_demo_market_csv, seed_demo_data
from utils.indicators import add_all_indicators
from utils.ml_model import train_and_evaluate_models


def test_long_trade_metrics():
    m = calculate_trade_metrics(
        direction="Long",
        entry_price=100.0,
        exit_price=112.0,
        quantity=10,
        stop_loss=95.0,
        target=115.0,
        charges=15.0,
    )
    assert m["gross_pnl"] == 120.0
    assert m["net_pnl"] == 105.0
    assert m["risk_amount"] == 50.0
    assert m["planned_rr"] == 3.0
    assert m["realized_r"] == 2.1
    assert m["outcome"] == "Win"


def test_short_trade_metrics():
    m = calculate_trade_metrics(
        direction="Short",
        entry_price=200.0,
        exit_price=185.0,
        quantity=5,
        stop_loss=205.0,
        target=180.0,
        charges=10.0,
    )
    assert m["gross_pnl"] == 75.0
    assert m["net_pnl"] == 65.0
    assert m["risk_amount"] == 25.0
    assert m["planned_rr"] == 4.0
    assert m["realized_r"] == 2.6
    assert m["outcome"] == "Win"


def test_short_trade_loss():
    m = calculate_trade_metrics(
        direction="Short",
        entry_price=200.0,
        exit_price=210.0,
        quantity=5,
        stop_loss=205.0,
        target=190.0,
        charges=5.0,
    )
    assert m["gross_pnl"] == -50.0
    assert m["net_pnl"] == -55.0
    assert m["outcome"] == "Loss"


def test_empty_analytics_safe():
    stats = calculate_journal_analytics(pd.DataFrame())
    assert stats["total_trades"] == 0
    assert stats["win_rate"] == 0.0
    assert stats["profit_factor"] == 0.0
    assert stats["max_drawdown"] == 0.0


def test_journal_analytics_metrics():
    df = pd.DataFrame([
        {"id": 1, "trade_date": "2026-10-01", "instrument": "TCS.NS", "direction": "Long", "entry_price": 100, "exit_price": 120, "quantity": 10, "stop_loss": 90, "target": 120, "charges": 0},
        {"id": 2, "trade_date": "2026-10-02", "instrument": "TCS.NS", "direction": "Long", "entry_price": 100, "exit_price": 90, "quantity": 10, "stop_loss": 90, "target": 120, "charges": 0},
        {"id": 3, "trade_date": "2026-10-03", "instrument": "TCS.NS", "direction": "Long", "entry_price": 100, "exit_price": 110, "quantity": 10, "stop_loss": 90, "target": 120, "charges": 0},
    ])
    stats = calculate_journal_analytics(df)
    assert stats["total_trades"] == 3
    assert stats["winning_trades"] == 2
    assert stats["losing_trades"] == 1
    assert math.isclose(stats["gross_profit"], 300.0)
    assert math.isclose(stats["gross_loss"], 100.0)
    assert math.isclose(stats["net_profit"], 200.0)
    assert math.isclose(stats["profit_factor"], 3.0)
    assert math.isclose(stats["max_drawdown"], 100.0)


def test_risk_calculator_validation_and_math():
    ok = calculate_risk_position(100000, 1.0, 1000, 980, 1060, "Long")
    assert ok["valid"] is True
    assert ok["position_size"] == 50
    assert ok["max_loss"] == 1000.0
    assert ok["potential_profit"] == 3000.0
    assert ok["rr_ratio"] == 3.0

    bad_long = calculate_risk_position(100000, 1.0, 1000, 1020, 1060, "Long")
    assert bad_long["valid"] is False

    bad_short = calculate_risk_position(100000, 1.0, 1000, 980, 950, "Short")
    assert bad_short["valid"] is False


def test_portfolio_currency_separation():
    holdings = pd.DataFrame([
        {"id": 1, "symbol": "RELIANCE.NS", "purchase_date": "2026-01-01", "avg_buy_price": 2500.0, "quantity": 10, "currency": "INR", "is_demo": 0},
        {"id": 2, "symbol": "BTC-USD", "purchase_date": "2026-01-01", "avg_buy_price": 60000.0, "quantity": 0.1, "currency": "USD", "is_demo": 0},
    ])
    val_df, totals = calculate_portfolio_metrics(holdings, {"RELIANCE.NS": 2750.0, "BTC-USD": 65000.0})
    assert "INR" in totals and "USD" in totals
    assert math.isclose(totals["INR"]["unrealized_pnl"], 2500.0)
    assert math.isclose(totals["USD"]["unrealized_pnl"], 500.0)
    assert math.isclose(val_df.loc[val_df["symbol"] == "RELIANCE.NS", "allocation_pct"].iloc[0], 100.0)


def test_database_crud_and_csv_import():
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "test.db")
        init_db(db)

        # Trade CRUD
        tid = add_trade(db, {
            "trade_date": "2026-11-01", "instrument": "INFY.NS", "market_segment": "Equity (NSE/BSE)",
            "direction": "Long", "entry_price": 1500, "exit_price": 1550, "quantity": 5,
            "stop_loss": 1480, "target": 1560, "charges": 10, "strategy": "Breakout",
        })
        assert tid > 0
        df = get_trades(db)
        assert len(df) == 1 and df.iloc[0]["net_pnl"] == 240.0

        assert update_trade(db, tid, {
            "trade_date": "2026-11-01", "instrument": "INFY.NS", "market_segment": "Equity (NSE/BSE)",
            "direction": "Long", "entry_price": 1500, "exit_price": 1520, "quantity": 5,
            "stop_loss": 1480, "target": 1560, "charges": 10, "strategy": "Breakout",
        })
        assert get_trades(db).iloc[0]["net_pnl"] == 90.0
        assert delete_trade(db, tid)
        assert get_trades(db).empty

        # CSV import
        csv_df = pd.DataFrame([
            {"trade_date": "2026-11-05", "instrument": "TCS.NS", "direction": "Long", "entry_price": 3800, "exit_price": 3850, "quantity": 2},
            {"trade_date": "2026-11-06", "instrument": "TCS.NS", "direction": "Invalid", "entry_price": 3800, "exit_price": 3850, "quantity": 2},
        ])
        inserted, errs = import_trades_csv(db, csv_df)
        assert inserted == 1 and len(errs) == 1

        # Holdings CRUD
        hid = add_holding(db, "SBIN.NS", "2026-05-01", 750.0, 20.0, "INR")
        assert len(get_holdings(db)) == 1
        assert update_holding(db, hid, "SBIN.NS", "2026-05-01", 760.0, 25.0, "INR")
        assert get_holdings(db).iloc[0]["quantity"] == 25.0
        assert delete_holding(db, hid)
        assert get_holdings(db).empty

        # Watchlist duplicate prevention
        assert add_watchlist_item(db, "RELIANCE.NS", "Reliance", "INR") is True
        assert add_watchlist_item(db, "reliance.ns", "Reliance", "INR") is False
        assert len(get_watchlist(db)) == 1
        assert remove_watchlist_item(db, "RELIANCE.NS") is True
        assert get_watchlist(db).empty


def test_visitor_session_isolation_and_demo_mode():
    db_a = get_db_path("visitor_alpha_test")
    db_b = get_db_path("visitor_beta_test")
    assert db_a != db_b
    for p in (db_a, db_b):
        if os.path.exists(p):
            os.remove(p)

    init_db(db_a)
    init_db(db_b)
    add_trade(db_a, {
        "trade_date": "2026-12-01", "instrument": "ITC.NS", "market_segment": "Equity (NSE/BSE)",
        "direction": "Long", "entry_price": 450, "exit_price": 460, "quantity": 10,
    })
    assert len(get_trades(db_a)) == 1
    assert get_trades(db_b).empty

    seed_demo_data(db_b, reset=True)
    assert len(get_trades(db_b)) == 50
    assert len(get_holdings(db_b)) == 5
    assert len(get_watchlist(db_b)) == 10

    insights = generate_rule_based_insights(get_trades(db_b))
    assert len(insights) > 0

    for p in (db_a, db_b):
        if os.path.exists(p):
            os.remove(p)


def test_ml_pipeline_no_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "market.csv")
        full = generate_demo_market_csv(csv_path, seed=42)
        sub = full[full["Symbol"] == "RELIANCE.NS"].copy()
        sub["Date"] = pd.to_datetime(sub["Date"])
        ohlcv = sub.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]

        # Verify indicators compute cleanly
        ind = add_all_indicators(ohlcv)
        assert "EMA_9" in ind and "RSI_14" in ind and "MACD" in ind and "BB_Upper" in ind

        ml = train_and_evaluate_models(ohlcv, test_ratio=0.25)
        assert ml["ok"] is True
        # Chronological split: train_end strictly before test_start, test_end strictly before inference_date
        assert ml["train_end"] < ml["test_start"]
        assert ml["test_end"] < ml["inference_date"]
        assert "Random Forest" in ml["models"]
        assert "Logistic Regression" in ml["models"]
        assert "Baseline (Majority)" in ml["models"]
        assert 0.0 <= ml["models"]["Random Forest"]["prob_up"] <= 100.0

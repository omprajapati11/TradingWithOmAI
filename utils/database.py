"""
SQLite database layer for TradingWithOm AI.

Features:
  - Parameterized SQL queries everywhere (prevents SQL injection).
  - Clean schema for trades, holdings, watchlist, and preferences.
  - Automatic session-isolated SQLite database when running on public
    Streamlit Cloud so visitors never see each other's data.
  - CSV import/export validation helpers.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config import DATA_DIR, LOCAL_DB_PATH
from utils.calculations import enrich_trades_df


def is_cloud_environment() -> bool:
    """Heuristic check for Streamlit Community Cloud or ephemeral hosted environments."""
    return bool(
        os.environ.get("STREAMLIT_SHARING_MODE")
        or os.environ.get("HOME", "").startswith("/home/appuser")
        or os.environ.get("IS_STREAMLIT_CLOUD") == "1"
    )


def get_db_path(session_id: Optional[str] = None) -> str:
    """
    Resolve the SQLite database file path.
    - Locally: persists in `data/tradingwithom.db` unless `session_id` is explicitly provided.
    - On cloud deployments: uses a temporary per-session SQLite file for visitor isolation.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    if session_id:
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))[:36] or str(uuid.uuid4())
        session_dir = os.path.join(tempfile.gettempdir(), "tradingwithom_sessions")
        os.makedirs(session_dir, exist_ok=True)
        return os.path.join(session_dir, f"session_{safe_id}.db")
    return LOCAL_DB_PATH


@contextmanager
def get_connection(db_path: str):
    """Context manager yielding a SQLite connection with row access and auto-commit."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    """Create all required tables if they do not already exist."""
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                instrument TEXT NOT NULL,
                market_segment TEXT NOT NULL,
                direction TEXT NOT NULL CHECK(direction IN ('Long', 'Short')),
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                quantity REAL NOT NULL,
                stop_loss REAL DEFAULT 0.0,
                target REAL DEFAULT 0.0,
                charges REAL DEFAULT 0.0,
                strategy TEXT DEFAULT 'Custom Strategy',
                timeframe TEXT DEFAULT '15m',
                entry_reason TEXT DEFAULT '',
                exit_reason TEXT DEFAULT '',
                emotion TEXT DEFAULT 'Neutral',
                mistakes TEXT DEFAULT 'None',
                notes TEXT DEFAULT '',
                is_demo INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS holdings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                purchase_date TEXT NOT NULL,
                avg_buy_price REAL NOT NULL,
                quantity REAL NOT NULL,
                currency TEXT DEFAULT 'INR',
                is_demo INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL UNIQUE,
                display_name TEXT DEFAULT '',
                currency TEXT DEFAULT 'INR',
                is_demo INTEGER DEFAULT 0,
                added_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )


# ---------------------------------------------------------------------------
# Preferences CRUD
# ---------------------------------------------------------------------------
def get_preference(db_path: str, key: str, default: str = "") -> str:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_preference(db_path: str, key: str, value: str) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO preferences (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(key), str(value)),
        )


# ---------------------------------------------------------------------------
# Trades CRUD
# ---------------------------------------------------------------------------
TRADE_COLUMNS = [
    "trade_date", "instrument", "market_segment", "direction",
    "entry_price", "exit_price", "quantity", "stop_loss", "target",
    "charges", "strategy", "timeframe", "entry_reason", "exit_reason",
    "emotion", "mistakes", "notes", "is_demo",
]


def add_trade(db_path: str, trade: Dict) -> int:
    """Insert a new trade record and return its generated Trade ID."""
    values = [
        str(trade.get("trade_date", "")),
        str(trade.get("instrument", "")).strip().upper(),
        str(trade.get("market_segment", "Equity (NSE/BSE)")),
        "Short" if str(trade.get("direction", "Long")).strip().title() == "Short" else "Long",
        float(trade.get("entry_price", 0.0)),
        float(trade.get("exit_price", 0.0)),
        float(trade.get("quantity", 0.0)),
        float(trade.get("stop_loss", 0.0) or 0.0),
        float(trade.get("target", 0.0) or 0.0),
        float(trade.get("charges", 0.0) or 0.0),
        str(trade.get("strategy", "Custom Strategy")),
        str(trade.get("timeframe", "15m")),
        str(trade.get("entry_reason", "")),
        str(trade.get("exit_reason", "")),
        str(trade.get("emotion", "Neutral")),
        str(trade.get("mistakes", "None")),
        str(trade.get("notes", "")),
        int(trade.get("is_demo", 0)),
    ]
    placeholders = ", ".join(["?"] * len(TRADE_COLUMNS))
    cols = ", ".join(TRADE_COLUMNS)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"INSERT INTO trades ({cols}) VALUES ({placeholders})", values)
        return int(cur.lastrowid)


def update_trade(db_path: str, trade_id: int, trade: Dict) -> bool:
    """Update an existing trade record by ID."""
    set_clause = ", ".join([f"{col} = ?" for col in TRADE_COLUMNS if col != "is_demo"])
    values = [
        str(trade.get("trade_date", "")),
        str(trade.get("instrument", "")).strip().upper(),
        str(trade.get("market_segment", "Equity (NSE/BSE)")),
        "Short" if str(trade.get("direction", "Long")).strip().title() == "Short" else "Long",
        float(trade.get("entry_price", 0.0)),
        float(trade.get("exit_price", 0.0)),
        float(trade.get("quantity", 0.0)),
        float(trade.get("stop_loss", 0.0) or 0.0),
        float(trade.get("target", 0.0) or 0.0),
        float(trade.get("charges", 0.0) or 0.0),
        str(trade.get("strategy", "Custom Strategy")),
        str(trade.get("timeframe", "15m")),
        str(trade.get("entry_reason", "")),
        str(trade.get("exit_reason", "")),
        str(trade.get("emotion", "Neutral")),
        str(trade.get("mistakes", "None")),
        str(trade.get("notes", "")),
        int(trade_id),
    ]
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE trades SET {set_clause} WHERE id = ?", values)
        return cur.rowcount > 0


def delete_trade(db_path: str, trade_id: int) -> bool:
    """Delete a trade record by ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM trades WHERE id = ?", (int(trade_id),))
        return cur.rowcount > 0


def get_trades(db_path: str, include_demo: Optional[bool] = None) -> pd.DataFrame:
    """Fetch trades from SQLite and return an enriched DataFrame."""
    query = "SELECT * FROM trades"
    params: Tuple = ()
    if include_demo is True:
        query += " WHERE is_demo = 1"
    elif include_demo is False:
        query += " WHERE is_demo = 0"
    query += " ORDER BY trade_date ASC, id ASC"

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return enrich_trades_df(df)


def import_trades_csv(db_path: str, df_csv: pd.DataFrame, is_demo: int = 0) -> Tuple[int, List[str]]:
    """
    Validate and bulk-insert trades from an uploaded CSV DataFrame.
    Returns (inserted_count, list_of_error_messages).
    """
    required = {"trade_date", "instrument", "direction", "entry_price", "exit_price", "quantity"}
    cols_lower = {c.strip().lower(): c for c in df_csv.columns}
    missing = required - set(cols_lower.keys())
    if missing:
        return 0, [f"Missing required CSV columns: {', '.join(sorted(missing))}"]

    df_norm = df_csv.rename(columns={orig: orig.strip().lower() for orig in df_csv.columns})
    inserted = 0
    errors: List[str] = []

    for idx, row in df_norm.iterrows():
        try:
            direction = str(row["direction"]).strip().title()
            if direction not in ("Long", "Short"):
                errors.append(f"Row {idx + 2}: Invalid direction '{row['direction']}' (use Long or Short).")
                continue
            entry_p = float(row["entry_price"])
            exit_p = float(row["exit_price"])
            qty = float(row["quantity"])
            if entry_p <= 0 or exit_p <= 0 or qty <= 0:
                errors.append(f"Row {idx + 2}: Prices and quantity must be positive.")
                continue
            instrument = str(row["instrument"]).strip().upper()
            if not instrument:
                errors.append(f"Row {idx + 2}: Instrument name cannot be empty.")
                continue
            trade_date = pd.to_datetime(row["trade_date"], errors="raise").strftime("%Y-%m-%d")

            trade = {
                "trade_date": trade_date,
                "instrument": instrument,
                "market_segment": str(row.get("market_segment", "Equity (NSE/BSE)") or "Equity (NSE/BSE)"),
                "direction": direction,
                "entry_price": entry_p,
                "exit_price": exit_p,
                "quantity": qty,
                "stop_loss": float(row.get("stop_loss", 0.0) or 0.0),
                "target": float(row.get("target", 0.0) or 0.0),
                "charges": float(row.get("charges", 0.0) or 0.0),
                "strategy": str(row.get("strategy", "Custom Strategy") or "Custom Strategy"),
                "timeframe": str(row.get("timeframe", "15m") or "15m"),
                "entry_reason": str(row.get("entry_reason", "") or ""),
                "exit_reason": str(row.get("exit_reason", "") or ""),
                "emotion": str(row.get("emotion", "Neutral") or "Neutral"),
                "mistakes": str(row.get("mistakes", "None") or "None"),
                "notes": str(row.get("notes", "") or ""),
                "is_demo": is_demo,
            }
            add_trade(db_path, trade)
            inserted += 1
        except Exception as exc:
            errors.append(f"Row {idx + 2}: {exc}")

    return inserted, errors


# ---------------------------------------------------------------------------
# Holdings CRUD
# ---------------------------------------------------------------------------
def add_holding(
    db_path: str,
    symbol: str,
    purchase_date: str,
    avg_buy_price: float,
    quantity: float,
    currency: str = "INR",
    is_demo: int = 0,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO holdings (symbol, purchase_date, avg_buy_price, quantity, currency, is_demo)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (symbol.strip().upper(), str(purchase_date), float(avg_buy_price), float(quantity), currency.upper(), int(is_demo)),
        )
        return int(cur.lastrowid)


def update_holding(
    db_path: str,
    holding_id: int,
    symbol: str,
    purchase_date: str,
    avg_buy_price: float,
    quantity: float,
    currency: str = "INR",
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE holdings
            SET symbol = ?, purchase_date = ?, avg_buy_price = ?, quantity = ?, currency = ?
            WHERE id = ?
            """,
            (symbol.strip().upper(), str(purchase_date), float(avg_buy_price), float(quantity), currency.upper(), int(holding_id)),
        )
        return cur.rowcount > 0


def delete_holding(db_path: str, holding_id: int) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM holdings WHERE id = ?", (int(holding_id),))
        return cur.rowcount > 0


def get_holdings(db_path: str, include_demo: Optional[bool] = None) -> pd.DataFrame:
    query = "SELECT * FROM holdings"
    if include_demo is True:
        query += " WHERE is_demo = 1"
    elif include_demo is False:
        query += " WHERE is_demo = 0"
    query += " ORDER BY id ASC"
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn)


# ---------------------------------------------------------------------------
# Watchlist CRUD
# ---------------------------------------------------------------------------
def add_watchlist_item(
    db_path: str,
    symbol: str,
    display_name: str = "",
    currency: str = "INR",
    is_demo: int = 0,
) -> bool:
    """Add symbol to watchlist. Returns False if duplicate."""
    sym = symbol.strip().upper()
    if not sym:
        return False
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO watchlist (symbol, display_name, currency, is_demo)
                VALUES (?, ?, ?, ?)
                """,
                (sym, display_name.strip() or sym, currency.upper(), int(is_demo)),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def remove_watchlist_item(db_path: str, symbol: str) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM watchlist WHERE UPPER(symbol) = ?", (symbol.strip().upper(),))
        return cur.rowcount > 0


def get_watchlist(db_path: str) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM watchlist ORDER BY id ASC", conn)


def clear_demo_records(db_path: str) -> None:
    """Remove all records flagged as demonstration data."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM trades WHERE is_demo = 1")
        conn.execute("DELETE FROM holdings WHERE is_demo = 1")
        conn.execute("DELETE FROM watchlist WHERE is_demo = 1")


def clear_all_records(db_path: str) -> None:
    """Clear all trades, holdings, and watchlist records."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM trades")
        conn.execute("DELETE FROM holdings")
        conn.execute("DELETE FROM watchlist")

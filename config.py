# TradingWithOm AI - Editable Configuration
# Keep student, college, and branding details centralized here for easy updates.

APP_NAME = "TradingWithOm AI"
APP_TAGLINE = "AI-Powered Market Analytics & Intelligent Trading Journal"
APP_VERSION = "1.0.0"

# Student & Academic Metadata (Editable for college submission / viva)
STUDENT_NAME = "Prajapati Om Mukeshbhai"
COLLEGE_NAME = "Silver Oak College of Engineering and Technology"
DEPARTMENT = "Computer Engineering"
INTERNSHIP_DOMAIN = "Artificial Intelligence and Data Science"

# Color Palette (Original Dark Fintech Theme)
COLORS = {
    "background": "#080D18",
    "sidebar": "#0F172A",
    "card": "#151F32",
    "card_hover": "#1C2A44",
    "border": "#24324D",
    "primary": "#3B82F6",
    "primary_light": "#60A5FA",
    "profit": "#00C896",
    "loss": "#FF4D6D",
    "warning": "#F59E0B",
    "text": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

# Fixed random seed for reproducible demo data and ML models
RANDOM_SEED = 42

# Tracked Market Universe (yfinance symbols + friendly metadata)
MARKET_INSTRUMENTS = [
    {"symbol": "^NSEI", "name": "NIFTY 50", "category": "Index", "currency": "INR"},
    {"symbol": "^NSEBANK", "name": "BANK NIFTY", "category": "Index", "currency": "INR"},
    {"symbol": "^BSESN", "name": "SENSEX", "category": "Index", "currency": "INR"},
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries", "category": "Equity", "currency": "INR"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "category": "Equity", "currency": "INR"},
    {"symbol": "INFY.NS", "name": "Infosys", "category": "Equity", "currency": "INR"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "category": "Equity", "currency": "INR"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank", "category": "Equity", "currency": "INR"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "category": "Equity", "currency": "INR"},
    {"symbol": "ITC.NS", "name": "ITC Limited", "category": "Equity", "currency": "INR"},
    {"symbol": "BTC-USD", "name": "Bitcoin (USD)", "category": "Crypto", "currency": "USD"},
    {"symbol": "GC=F", "name": "Gold Futures", "category": "Commodity", "currency": "USD"},
]

SYMBOL_NAME_MAP = {item["symbol"]: item["name"] for item in MARKET_INSTRUMENTS}
SYMBOL_CURRENCY_MAP = {item["symbol"]: item["currency"] for item in MARKET_INSTRUMENTS}

# Trading Journal Options
MARKET_SEGMENTS = [
    "Equity (NSE/BSE)",
    "Index F&O",
    "Stock F&O",
    "Commodity",
    "Crypto",
    "Forex",
]

STRATEGY_OPTIONS = [
    "Breakout",
    "Support and Resistance",
    "Liquidity Sweep",
    "Fair Value Gap",
    "Order Block",
    "Scalping",
    "Intraday",
    "Swing Trading",
    "Custom Strategy",
]

EMOTION_OPTIONS = [
    "Confident",
    "Fear",
    "Greed",
    "FOMO",
    "Revenge Trading",
    "Neutral",
]

TIMEFRAME_OPTIONS = [
    "1m", "5m", "15m", "30m", "1H", "4H", "1D", "1W"
]

MISTAKE_OPTIONS = [
    "None",
    "Entered Early",
    "Chased Price / FOMO",
    "No Stop Loss",
    "Moved Stop Loss",
    "Over-leveraged / Oversized",
    "Exited Too Early",
    "Revenge Trade",
    "Ignored Setup Rules",
    "Overtrading",
]

# Historical periods for Stock Analysis / Backtesting
PERIOD_OPTIONS = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
}

# Navigation items (label, icon key)
NAV_PAGES = [
    ("Dashboard", "dashboard"),
    ("Market Overview", "market"),
    ("Stock Analysis", "analysis"),
    ("AI Prediction", "prediction"),
    ("Trading Journal", "journal"),
    ("Journal Analytics", "analytics"),
    ("Intelligent Trade Review", "review"),
    ("Portfolio Manager", "portfolio"),
    ("Watchlist", "watchlist"),
    ("Risk Calculator", "risk"),
    ("Strategy Backtesting", "backtesting"),
    ("Reports", "reports"),
    ("About Project", "about"),
]

# Data directories
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DEMO_MARKET_CSV = os.path.join(DATA_DIR, "demo_market.csv")
DEMO_TRADES_CSV = os.path.join(DATA_DIR, "demo_trades.csv")
LOCAL_DB_PATH = os.path.join(DATA_DIR, "tradingwithom.db")

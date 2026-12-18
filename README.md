# TradingWithOm AI

**Tagline:** AI-Powered Market Analytics & Intelligent Trading Journal

An advanced, modular fintech analytics platform and intelligent trading journal built with Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, `yfinance`, and SQLite — designed as an AI & Data Science internship project.

- **Developed By:** Prajapati Om Mukeshbhai
- **College:** Silver Oak College of Engineering and Technology
- **Department:** Computer Engineering
- **Internship Domain:** Artificial Intelligence and Data Science

> All student and college metadata can be edited in one place: [`config.py`](config.py).

---

## Key Features

1. **Executive Dashboard:** Real-time-calculated KPIs from stored SQLite data (investment, portfolio value, unrealized & realized P&L, win rate, profit factor, max drawdown), equity curve, allocation donut, index strip, watchlist preview, and rule-based performance insights.
2. **Market Overview:** Delayed/latest available quotes via `yfinance` for Indian indices (`^NSEI`, `^NSEBANK`, `^BSESN`), major NSE equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`, `ITC.NS`), `BTC-USD`, and Gold Futures (`GC=F`), with heatmap, gainers/losers, caching, and automatic offline CSV fallback.
3. **Stock Analysis:** Interactive Plotly candlestick chart with toggleable EMA 9/21/50/200, RSI (14), MACD, Bollinger Bands, rolling support/resistance, volume, daily returns distribution, rolling annualized volatility, and beginner-friendly indicator explanations.
4. **AI Stock Prediction:** On-demand Scikit-learn pipeline (`RandomForestClassifier` & `LogisticRegression`) predicting next-trading-day closing direction (`Up` vs `Down/Flat`) with strict chronological splitting, walk-forward validation (`TimeSeriesSplit`), majority-class baseline comparison, confusion matrices, feature importance, and transparent limitation notes.
5. **Trading Journal:** Full CRUD (Add, Edit, Delete, View) with auto-calculated Gross/Net P&L, risk amount, planned R:R, realized R-multiple, return %, outcome, long/short math, multi-criteria filtering, and documented CSV import/export.
6. **Journal Analytics:** 11 interactive charts (cumulative P&L, equity curve, drawdown, daily P&L, monthly performance, calendar heatmap, strategy breakdown, emotion breakdown, long vs short, win/loss pie, realized R histogram) and full quantitative statistics.
7. **Intelligent Trade Review:** Transparent local **rule-based** engine (zero external AI API) detecting emotional losses (`FOMO`, `Revenge Trading`), recurring mistakes, missing stop losses, overtrading days, oversized position risks, tilt after consecutive losses, and top/bottom strategies.
8. **Portfolio Manager:** Full CRUD for equity/asset holdings with currency-separated valuation (INR vs USD), return %, and allocation donut charts.
9. **Watchlist:** Duplicate-safe watchlist with latest available price, daily % change, 20-day sparklines, and one-click jump to Stock Analysis.
10. **Risk Calculator:** Position sizing, risk budget, risk-reward ratio, breakeven win rate, max loss, potential profit, validation for long/short stop-loss & target order, and visual price ladder.
11. **Strategy Backtesting:** Look-ahead-free simulator for **EMA 9/21 Crossover**, **RSI Mean Reversion**, and **Moving Average Crossover** with next-bar-open execution, brokerage/taxes, slippage, buy-and-hold comparison, drawdown curve, and trade markers.
12. **Reports & Exports:** Date-filtered CSV downloads for journal, portfolio, monthly performance, strategy analysis, backtesting results, and ML evaluation report (`.txt`).
13. **About Project:** Dynamic academic profile, problem statement, objectives, stack, ML methodology, limitations, and disclaimers.

---

## Technology Stack

- **Python** (3.11+ recommended)
- **Streamlit** (dark fintech UI with custom CSS)
- **Pandas & NumPy** (data manipulation & vectorized indicators)
- **Scikit-learn** (ML classifiers, pipelines, chronological CV)
- **Plotly** (interactive financial visualizations)
- **yfinance** (free delayed Yahoo Finance market data)
- **SQLite3** (local persistent DB & session-isolated cloud DB)
- **Pytest** (automated unit testing)

No React, Node.js, MongoDB, paid APIs, or API keys are required.

---

## Project Structure

```text
TradingWithOmAI/
├── app.py                     # Main entry point, sidebar, routing & session isolation
├── config.py                  # Editable branding, student metadata, palette & constants
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml            # Dark theme & server defaults
├── assets/
│   └── style.css              # Custom fintech dark stylesheet
├── data/
│   ├── demo_market.csv        # Offline synthetic OHLCV dataset (12 instruments, seed=42)
│   └── demo_trades.csv        # 50 realistic synthetic sample trades (seed=42)
├── modules/
│   ├── dashboard.py
│   ├── market.py
│   ├── stock_analysis.py
│   ├── prediction.py
│   ├── journal.py
│   ├── analytics.py
│   ├── trade_review.py
│   ├── portfolio.py
│   ├── watchlist.py
│   ├── risk_calculator.py
│   ├── backtesting.py
│   ├── reports.py
│   └── about.py
├── utils/
│   ├── calculations.py        # Shared P&L, R-multiple, analytics, portfolio & risk math
│   ├── indicators.py          # EMA, SMA, RSI, MACD, Bollinger Bands, S/R, volatility
│   ├── database.py            # Parameterized SQLite CRUD & cloud session isolation
│   ├── market_data.py         # yfinance wrapper + caching + offline CSV fallback
│   ├── ml_model.py            # Leakage-free ML pipeline & walk-forward evaluation
│   ├── backtest_engine.py     # Next-bar-open backtesting simulator
│   ├── demo_data.py           # Fixed-seed demo dataset generator & seeder
│   └── ui.py                  # Reusable KPI cards, headers, badges & Plotly theme
└── tests/
    ├── test_calculations.py
    └── test_backtesting.py
```

---

## Local Installation & Execution (Windows PowerShell)

```powershell
# 1. Create virtual environment (only if .venv does not exist)
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Database & Demo Mode Explanation

SQLite stores four normalized tables using parameterized queries (`?` placeholders) to prevent SQL injection:

- `trades` — journal entries with strategy, psychology, stop loss, target, brokerage, and `is_demo` flag
- `holdings` — portfolio holdings with symbol, buy date, average buy price, quantity, currency, and `is_demo` flag
- `watchlist` — unique ticker symbols (`UNIQUE` constraint prevents duplicates)
- `preferences` — app initialization and demo-mode flags

On first launch, **50 synthetic trades**, **5 sample holdings**, and **10 watchlist instruments** (generated deterministically with fixed seed `42`) are seeded and clearly flagged as `DEMO`. Use the sidebar buttons to **Clear Demo** or **Reset Demo** at any time.

### Visitor Data Isolation (Public Deployment)
When deployed on Streamlit Community Cloud (detected automatically via environment variables), each visitor session receives its own temporary SQLite file in the OS temp directory (`session_<uuid>.db`), ensuring one visitor never sees another visitor's trades or portfolio. Note that cloud session storage is ephemeral and may reset when the session restarts.

---

## Machine Learning Explanation & Limitations

- **Objective:** Binary classification — estimate whether `Close[t+1] > Close[t]`.
- **Models:** `RandomForestClassifier` (ensemble trees) and `LogisticRegression` (linear baseline inside `StandardScaler` pipeline).
- **Features:** Lagged daily returns (`1, 2, 3, 5`), EMA ratios (`9/21`, `21/50`, `Close/21`), RSI (14), normalized MACD & histogram, 10D/20D volatility, volume % change & ratio, 5D/10D momentum, and intraday high-low range %.
- **No Data Leakage:** Strictly chronological train/test split (no shuffling), `TimeSeriesSplit` expanding-window walk-forward validation, and the latest completed candle is kept strictly separate for inference.
- **Baseline:** Compared against a majority-class predictor trained only on the training slice.
- **Limitations:** Historical daily OHLCV prices alone cannot capture breaking news, earnings, macro shifts, or market microstructure. Predicted probabilities are **not** financial advice or guaranteed future returns.

---

## Financial Formulas Used

- **Long Gross P&L:** `(Exit Price − Entry Price) × Quantity`
- **Short Gross P&L:** `(Entry Price − Exit Price) × Quantity`
- **Net P&L:** `Gross P&L − Brokerage & Charges`
- **Risk Amount:** `|Entry Price − Stop Loss| × Quantity`
- **Planned Risk-Reward (R:R):** `|Target − Entry Price| ÷ |Entry Price − Stop Loss|`
- **Realized R Multiple:** `Net P&L ÷ Risk Amount`
- **Profit Factor:** `Gross Profit ÷ |Gross Loss|`
- **Expectancy:** `(Win Rate × Avg Win) − (Loss Rate × Avg Loss)`
- **Position Size:** `floor((Capital × Risk %) ÷ |Entry Price − Stop Loss|)`
- **Annualized Volatility:** `std(Daily Returns) × √252`

---

## GitHub Upload & Streamlit Community Cloud Deployment

1. Create a new public or private repository on GitHub (e.g., `TradingWithOmAI`).
2. Push your local project (the `.gitignore` automatically excludes `.venv/` and local `.db` files while keeping `data/demo_market.csv` and `data/demo_trades.csv`):
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: TradingWithOm AI"
   git branch -M main
   git remote add origin https://github.com/<your-username>/TradingWithOmAI.git
   git push -u origin main
   ```
3. Visit [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
4. Select your repository, branch `main`, and main file path `app.py`.
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt` automatically.

---

## Disclaimer

TradingWithOm AI is developed strictly for **educational and internship demonstration purposes**. It does not provide financial, investment, or trading advice. Historical backtests, delayed market data, and machine learning probability estimates do not guarantee future performance.

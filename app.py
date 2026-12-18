"""
TradingWithOm AI — Main Application Entry Point
Tagline: AI-Powered Market Analytics & Intelligent Trading Journal

Developed by: Prajapati Om Mukeshbhai
Silver Oak College of Engineering and Technology (Computer Engineering)
"""

from __future__ import annotations

import os
import uuid
import streamlit as st

from config import APP_NAME, APP_TAGLINE, ASSETS_DIR, NAV_PAGES
from modules.about import render_about_page
from modules.analytics import render_analytics_page
from modules.backtesting import render_backtesting_page
from modules.dashboard import render_dashboard_page
from modules.journal import render_journal_page
from modules.market import render_market_page
from modules.portfolio import render_portfolio_page
from modules.prediction import render_prediction_page
from modules.reports import render_reports_page
from modules.risk_calculator import render_risk_calculator_page
from modules.stock_analysis import render_stock_analysis_page
from modules.trade_review import render_trade_review_page
from modules.watchlist import render_watchlist_page
from utils.database import (
    clear_demo_records,
    get_db_path,
    get_preference,
    init_db,
    is_cloud_environment,
    set_preference,
)
from utils.demo_data import ensure_demo_csv_files, seed_demo_data


# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — Market Analytics & Trading Journal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = os.path.join(ASSETS_DIR, "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def _init_session_and_db() -> str:
    """
    Initialize SQLite storage and visitor isolation.
    - Locally: persists in `data/tradingwithom.db`.
    - Public Streamlit Cloud: creates an isolated per-session SQLite DB so
      different visitors never see each other's trades or portfolio.
    """
    ensure_demo_csv_files()
    cloud = is_cloud_environment()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())

    db_path = get_db_path(st.session_state["session_id"] if cloud else None)
    init_db(db_path)

    # First-run experience: seed demo dataset automatically once so dashboard looks rich
    initialized = get_preference(db_path, "app_initialized", "0")
    if initialized != "1":
        seed_demo_data(db_path, reset=False)
        set_preference(db_path, "app_initialized", "1")
        set_preference(db_path, "demo_mode", "1")

    return db_path


def _render_sidebar(db_path: str) -> tuple[str, bool]:
    """Render custom branded sidebar, navigation, demo controls, and offline toggle."""
    icon_map = {
        "dashboard": "▣",
        "market": "◈",
        "analysis": "◬",
        "prediction": "◉",
        "journal": "▤",
        "analytics": "▥",
        "review": "◎",
        "portfolio": "◫",
        "watchlist": "★",
        "risk": "◇",
        "backtesting": "↺",
        "reports": "⇩",
        "about": "ⓘ",
    }

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    with st.sidebar:
        # Brand identity header
        st.markdown(
            f"""
            <div class="brand-box">
                <div class="brand-row">
                    <div class="brand-mark">TO</div>
                    <div>
                        <div class="brand-name">{APP_NAME}</div>
                        <div class="brand-sub">AI Market Analytics & Journal</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation buttons
        st.caption("NAVIGATION")
        for label, icon_key in NAV_PAGES:
            is_active = st.session_state["current_page"] == label
            btn_type = "primary" if is_active else "secondary"
            glyph = icon_map.get(icon_key, "•")
            if st.button(f"{glyph}  {label}", key=f"nav_{icon_key}", type=btn_type, use_container_width=True):
                st.session_state["current_page"] = label
                st.rerun()

        st.divider()
        st.caption("DATA & DEMO CONTROLS")

        prefer_offline = st.toggle(
            "Offline Demo Market CSV",
            value=st.session_state.get("prefer_offline", False),
            help="Force synthetic offline OHLCV data (no internet calls). Automatic fallback also works when yfinance fails.",
            key="prefer_offline_toggle",
        )
        st.session_state["prefer_offline"] = prefer_offline

        demo_active = get_preference(db_path, "demo_mode", "1") == "1"
        c_d1, c_d2 = st.columns(2)
        if demo_active:
            if c_d1.button("Clear Demo", use_container_width=True, help="Remove all DEMO-tagged trades, holdings, and watchlist items"):
                st.session_state["confirm_clear_demo"] = True
        else:
            if c_d1.button("Load Demo", use_container_width=True, help="Load 50 synthetic trades, 5 holdings & 10 watchlist symbols"):
                seed_demo_data(db_path, reset=True)
                set_preference(db_path, "demo_mode", "1")
                st.success("Demo data loaded.")
                st.rerun()

        if c_d2.button("Reset Demo", use_container_width=True, help="Restore original 50 synthetic trades & sample portfolio"):
            st.session_state["confirm_reset_demo"] = True

        if st.session_state.get("confirm_clear_demo"):
            st.warning("Remove all DEMO records? Your custom entries will remain.")
            y1, y2 = st.columns(2)
            if y1.button("Yes, Clear", key="yes_clear_demo", type="primary", use_container_width=True):
                clear_demo_records(db_path)
                set_preference(db_path, "demo_mode", "0")
                st.session_state["confirm_clear_demo"] = False
                st.rerun()
            if y2.button("Cancel", key="no_clear_demo", use_container_width=True):
                st.session_state["confirm_clear_demo"] = False
                st.rerun()

        if st.session_state.get("confirm_reset_demo"):
            st.warning("Reset demo records back to the original seed dataset?")
            y1, y2 = st.columns(2)
            if y1.button("Yes, Reset", key="yes_reset_demo", type="primary", use_container_width=True):
                seed_demo_data(db_path, reset=True)
                set_preference(db_path, "demo_mode", "1")
                st.session_state["confirm_reset_demo"] = False
                st.success("Demo data restored.")
                st.rerun()
            if y2.button("Cancel", key="no_reset_demo", use_container_width=True):
                st.session_state["confirm_reset_demo"] = False
                st.rerun()

        if is_cloud_environment():
            st.info("Cloud Mode: Your data is isolated to this browser session and may be temporary.")
        else:
            st.caption("Storage: Local SQLite (`data/tradingwithom.db`)")

    return st.session_state["current_page"], prefer_offline


def main() -> None:
    _load_css()
    db_path = _init_session_and_db()
    page, prefer_offline = _render_sidebar(db_path)

    if page == "Dashboard":
        render_dashboard_page(db_path, prefer_offline=prefer_offline)
    elif page == "Market Overview":
        render_market_page(prefer_offline=prefer_offline)
    elif page == "Stock Analysis":
        render_stock_analysis_page(prefer_offline=prefer_offline)
    elif page == "AI Prediction":
        render_prediction_page(prefer_offline=prefer_offline)
    elif page == "Trading Journal":
        render_journal_page(db_path)
    elif page == "Journal Analytics":
        render_analytics_page(db_path)
    elif page == "Intelligent Trade Review":
        render_trade_review_page(db_path)
    elif page == "Portfolio Manager":
        render_portfolio_page(db_path, prefer_offline=prefer_offline)
    elif page == "Watchlist":
        render_watchlist_page(db_path, prefer_offline=prefer_offline)
    elif page == "Risk Calculator":
        render_risk_calculator_page()
    elif page == "Strategy Backtesting":
        render_backtesting_page(prefer_offline=prefer_offline)
    elif page == "Reports":
        render_reports_page(db_path, prefer_offline=prefer_offline)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()

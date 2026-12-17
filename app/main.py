"""
SmartBiz AI - Streamlit application entry point.

Run from the project root:
    streamlit run app\\main.py
"""

import sys
from pathlib import Path

# Make "src" and "app" importable when Streamlit starts this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="SmartBiz AI", page_icon="📦", layout="wide")

from app import styles
from src.services import analytics_service as svc

styles.apply_style()
styles.render_brand()

if not svc.database_ready():
    styles.empty_state(
        "Database not found",
        "Run this command in the project folder, then refresh this page:<br><br>"
        "<code>python -m src.database.load_database</code>",
    )
    st.stop()

pages = [
    st.Page("pages/executive_dashboard.py", title="Executive Dashboard", icon="📊", default=True),
    st.Page("pages/sales_analysis.py", title="Sales Analysis", icon="📈"),
    st.Page("pages/demand_forecasting.py", title="Demand Forecasting", icon="🔮"),
    st.Page("pages/inventory_monitoring.py", title="Inventory Monitoring", icon="📦"),
    st.Page("pages/reports.py", title="BI Reports", icon="🧾"),
]
navigation = st.navigation(pages)
st.sidebar.divider()
navigation.run()
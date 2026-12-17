"""SmartBiz AI - Business Intelligence Reports page."""

import streamlit as st

from app import styles
from app.filters import render_sidebar_filters
from src.services import analytics_service as svc
from src.services import report_builder as rb

styles.page_header("Business Intelligence Reports",
                   "Download ready-made reports as Excel or CSV. Filters in the sidebar apply.")

filters = render_sidebar_filters()
product_filters = dict(categories=filters["categories"], suppliers=filters["suppliers"])

if svc.get_kpis(**filters)["product_days"] == 0:
    styles.empty_state("No data for these filters",
                       "Nothing matches the selected dates, categories and suppliers.")
    st.stop()

REPORTS = {
    "Sales summary": "sales",
    "Inventory and reorder": "inventory",
    "Demand forecast": "forecast",
}
choice = st.radio("Report", list(REPORTS), horizontal=True)
kind = REPORTS[choice]

method = "recent_avg"
if kind == "inventory":
    label = st.radio("Demand estimate", ["28-day average (default)", "ML forecast"], horizontal=True)
    method = "recent_avg" if label.startswith("28") else "ml"

with st.spinner("Building report..."):
    try:
        if kind == "sales":
            report = rb.sales_report(filters["start_date"], filters["end_date"], **product_filters)
            file_stub = "sales_summary"
        elif kind == "inventory":
            report = rb.inventory_report(method, **product_filters)
            file_stub = f"inventory_{method}"
        else:
            report = rb.forecast_report(**product_filters)
            file_stub = "demand_forecast"
        excel_bytes = rb.to_excel_bytes(report)
    except Exception as error:
        styles.empty_state("Report could not be built", f"{error}")
        st.stop()

rows = {name: len(frame) for name, frame in report.items()}
st.caption("Sheets: " + " | ".join(f"{name} ({count} rows)" for name, count in rows.items()))

st.download_button("Download Excel report", excel_bytes, file_name=f"{file_stub}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                   type="primary")

styles.section("Preview")
sheet_name = st.selectbox("Sheet", list(report))
frame = report[sheet_name]
if frame.empty:
    styles.empty_state("This sheet is empty", "No rows for the selected filters.")
else:
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button("Download this sheet (CSV)", frame.to_csv(index=False).encode("utf-8"),
                       file_name=f"{file_stub}_{sheet_name.replace(' ', '_').lower()}.csv",
                       mime="text/csv")

styles.info_box("Every report includes a <b>Notes</b> sheet with its assumptions. "
                "The data is <b>synthetic</b>.")
"""SmartBiz AI - Demand Forecasting page."""

import plotly.graph_objects as go
import streamlit as st

from app import styles
from app.filters import render_sidebar_filters
from src.services import analytics_service as svc
from src.services import forecast_insights as fi

styles.page_header("Demand Forecasting",
                   "ML forecast of units for the next 30 days, with honest accuracy results.")

filters = render_sidebar_filters()
product_filters = dict(categories=filters["categories"], suppliers=filters["suppliers"])

comparison = svc.get_forecast_vs_recent(**product_filters)
if comparison.empty:
    styles.empty_state("No forecast available",
                       "No products match the selected category and supplier, "
                       "or the forecast has not been loaded into the database.")
    st.stop()

total_next = comparison["next_30d_forecast"].sum()
total_last = comparison["last_30d_actual"].sum()
change = (total_next / total_last - 1) * 100 if total_last else 0
revenue_forecast = svc.get_revenue_forecast(**product_filters)

c1, c2, c3, c4 = st.columns(4)
with c1:
    styles.kpi_card("Forecast units (30 days)", f"{total_next:,.0f}", "ML model, one forecast per product", styles.PRIMARY)
with c2:
    styles.kpi_card("Last 30 days actual", f"{total_last:,.0f}", "Real sales in the data", styles.GREEN)
with c3:
    styles.kpi_card("Change", f"{change:+.1f}%", "Forecast vs last 30 days", styles.AMBER)
with c4:
    styles.kpi_card("Revenue (estimate)", styles.money(revenue_forecast["forecast_revenue"].sum()),
                    "Units x recent median price", styles.PURPLE)

tab_total, tab_product, tab_accuracy = st.tabs(["All products", "Single product", "Accuracy and limits"])

# ---------------- Tab 1: totals ----------------
with tab_total:
    styles.section("Total daily units: last 90 days and next 30 days")
    history, forecast = fi.get_total_daily_history_and_forecast(**product_filters)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["date"], y=history["units"], name="Actual",
                             line=dict(color=styles.PRIMARY, width=2)))
    fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["units"], name="Forecast",
                             line=dict(color=styles.AMBER, width=2, dash="dash")))
    fig.update_layout(xaxis_title=None, yaxis_title="Units per day")
    st.plotly_chart(styles.style_figure(fig, height=400), use_container_width=True)

    styles.section("Forecast versus last 30 days, by product")
    st.dataframe(
        comparison[["product_name", "category", "next_30d_forecast", "last_30d_actual", "change_pct"]],
        hide_index=True, use_container_width=True,
        column_config={
            "product_name": "Product", "category": "Category",
            "next_30d_forecast": st.column_config.NumberColumn("Next 30 days (forecast)", format="%.0f"),
            "last_30d_actual": st.column_config.NumberColumn("Last 30 days (actual)", format="%d"),
            "change_pct": st.column_config.NumberColumn("Change %", format="%+.1f"),
        },
    )
    st.download_button("Download forecast (CSV)", comparison.to_csv(index=False).encode("utf-8"),
                       file_name="forecast_vs_recent.csv", mime="text/csv")

# ---------------- Tab 2: single product ----------------
with tab_product:
    names = comparison["product_name"].tolist()
    choice = st.selectbox("Product", names)
    row = comparison[comparison["product_name"] == choice].iloc[0]
    product_id = row["product_id"]

    history = fi.get_product_history(product_id)
    forecast = fi.get_product_forecast(product_id)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["sale_date"], y=history["units_sold"], name="Actual units",
                             line=dict(color=styles.PRIMARY, width=2)))
    fig.add_trace(go.Scatter(x=forecast["forecast_date"], y=forecast["forecast_units"], name="Forecast units",
                             line=dict(color=styles.AMBER, width=2, dash="dash")))
    stockout = history[history["available_stock"] == 0]
    if not stockout.empty:
        fig.add_trace(go.Scatter(x=stockout["sale_date"], y=stockout["units_sold"], mode="markers",
                                 name="Stockout day", marker=dict(color=styles.RED, size=8)))
    fig.update_layout(xaxis_title=None, yaxis_title="Units per day")
    st.plotly_chart(styles.style_figure(fig, height=420), use_container_width=True)

    a, b, c = st.columns(3)
    a.metric("Next 7 days", f"{forecast['forecast_units'].head(7).sum():,.0f}")
    b.metric("Next 14 days", f"{forecast['forecast_units'].head(14).sum():,.0f}")
    c.metric("Next 30 days", f"{forecast['forecast_units'].sum():,.0f}")
    if len(stockout):
        st.caption(f"Red dots are days with zero stock ({len(stockout)} in the last 90 days). "
                   "Sales on those days are lower than real demand.")

# ---------------- Tab 3: accuracy ----------------
with tab_accuracy:
    horizon, window = fi.get_backtest_tables()
    if horizon is None or window is None:
        styles.empty_state("Backtest results not found",
                           "Run <code>python -m src.forecasting.backtest</code> first.")
    else:
        styles.section("Accuracy of total demand over a window (per product)")
        st.dataframe(
            window, hide_index=True, use_container_width=True,
            column_config={
                "Window_Days": "Window (days)", "Windows": "Tests",
                "ML_WAPE_%": st.column_config.NumberColumn("ML error % (WAPE)", format="%.2f"),
                "Baseline_WAPE_%": st.column_config.NumberColumn("28-day average error %", format="%.2f"),
                "ML_Bias_%": st.column_config.NumberColumn("ML bias %", format="%.2f"),
                "Baseline_Bias_%": st.column_config.NumberColumn("Average bias %", format="%.2f"),
            },
        )
        styles.section("Accuracy by days ahead (single day, per product)")
        st.dataframe(
            horizon, hide_index=True, use_container_width=True,
            column_config={
                "Horizon_Day": "Days ahead", "Rows": "Tests",
                "ML_WAPE_%": st.column_config.NumberColumn("ML error % (WAPE)", format="%.2f"),
                "Baseline_WAPE_%": st.column_config.NumberColumn("28-day average error %", format="%.2f"),
                "ML_Bias_units": st.column_config.NumberColumn("ML bias (units)", format="%.2f"),
            },
        )

    styles.warn_box(
        "<b>Honest reading:</b> over 7, 14 and 30 day windows, the simple 28-day average was "
        "<b>more accurate</b> than the ML forecast in the backtest, so the inventory page uses the "
        "28-day average by default. The ML model was better for the next single day "
        "(31.5% vs 38.1% error). Lower error % is better."
    )
    styles.info_box(
        "<b>Assumptions of the forecast:</b> no promotions, price equal to the median of the last "
        "28 days, and no stockouts in the future. The data is <b>synthetic</b>."
    )
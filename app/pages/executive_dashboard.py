"""SmartBiz AI - Executive Dashboard page."""

import plotly.express as px
import streamlit as st

from app import styles
from app.filters import render_sidebar_filters
from src.services import analytics_service as svc

styles.page_header("Executive Dashboard",
                   "A one-screen summary of sales, stock health and the demand outlook.")

filters = render_sidebar_filters()
sales_filters = dict(start_date=filters["start_date"], end_date=filters["end_date"],
                     categories=filters["categories"], suppliers=filters["suppliers"])
product_filters = dict(categories=filters["categories"], suppliers=filters["suppliers"])

kpis = svc.get_kpis(**sales_filters)
if kpis["product_days"] == 0:
    styles.empty_state("No sales found",
                       "Nothing matches the selected dates, categories and suppliers. "
                       "Try widening the filters in the sidebar.")
    st.stop()

status = svc.get_status_summary("recent_avg", **product_filters)

# ---------------- KPI cards ----------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    styles.kpi_card("Revenue", styles.money(kpis["revenue"]), "Selected period", styles.PRIMARY)
with c2:
    styles.kpi_card("Units sold", f"{kpis['units']:,}", f"{kpis['products']} products", styles.GREEN)
with c3:
    styles.kpi_card("Gross margin", f"{kpis['gross_margin_pct']:.1f}%",
                    f"{styles.money(kpis['gross_margin'])} before other costs", styles.PURPLE)
with c4:
    styles.kpi_card("Stockout days", f"{kpis['stockout_day_pct']:.1f}%",
                    "Share of product-days with zero stock", styles.RED)

st.write("")
c5, c6, c7, c8 = st.columns(4)
with c5:
    styles.kpi_card("Products needing action", f"{status['urgent_products']} of {status['total_products']}",
                    f"As of {status['as_of_date']}", styles.AMBER)
with c6:
    styles.kpi_card("Stockout now", status["counts"]["Stockout"], "Products with zero stock today", styles.RED)
with c7:
    styles.kpi_card("Recommended order cost", styles.money(status["order_cost"]),
                    "Assumes nothing is already on order", styles.PRIMARY)
with c8:
    revenue_forecast = svc.get_revenue_forecast(**product_filters)
    estimate = revenue_forecast["forecast_revenue"].sum() if not revenue_forecast.empty else 0
    styles.kpi_card("Next 30 days revenue (estimate)", styles.money(estimate),
                    "Forecast units x recent median price", styles.GREEN)

# ---------------- Charts row 1 ----------------
left, right = st.columns([3, 2])
with left:
    styles.section("Monthly revenue")
    monthly = svc.get_monthly_revenue(**sales_filters)
    fig = px.area(monthly, x="month", y="revenue")
    fig.update_traces(line_color=styles.PRIMARY, fillcolor="rgba(37,99,235,0.12)")
    fig.update_layout(xaxis_title=None, yaxis_title="Revenue")
    st.plotly_chart(styles.style_figure(fig), use_container_width=True)

with right:
    styles.section("Revenue by category")
    categories = svc.get_category_summary(**sales_filters)
    fig = px.pie(categories, names="category", values="revenue", hole=0.55)
    fig.update_traces(textinfo="percent")
    st.plotly_chart(styles.style_figure(fig), use_container_width=True)

# ---------------- Charts row 2 ----------------
left, right = st.columns(2)
with left:
    styles.section("Stock status today")
    counts = status["counts"]
    status_df = {"status": list(counts.keys()), "products": list(counts.values())}
    fig = px.bar(status_df, x="status", y="products", color="status",
                 color_discrete_map=styles.STATUS_COLORS, text="products")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Products")
    st.plotly_chart(styles.style_figure(fig), use_container_width=True)

with right:
    styles.section("Top 10 products by revenue")
    top = svc.get_product_performance(**sales_filters).head(10).sort_values("revenue")
    fig = px.bar(top, x="revenue", y="product_name", orientation="h")
    fig.update_traces(marker_color=styles.AMBER)
    fig.update_layout(xaxis_title="Revenue", yaxis_title=None)
    st.plotly_chart(styles.style_figure(fig), use_container_width=True)

styles.info_box(
    "<b>Data note:</b> this project uses a <b>synthetic</b> (computer-generated) dataset, "
    "not real business data. Stock status and order cost use the stock level of the last day "
    "in the data and assume nothing is already on order."
)
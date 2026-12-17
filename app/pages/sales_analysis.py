"""SmartBiz AI - Sales Analysis page."""

from datetime import date

import plotly.express as px
import streamlit as st

from app import styles
from app.filters import render_sidebar_filters
from src.services import analytics_service as svc
from src.services import sales_insights as insights

styles.page_header("Sales Analysis",
                   "How revenue, units and products behave over time, by weekday and under promotions.")

filters = render_sidebar_filters()
sales_filters = dict(start_date=filters["start_date"], end_date=filters["end_date"],
                     categories=filters["categories"], suppliers=filters["suppliers"])

kpis = svc.get_kpis(**sales_filters)
if kpis["product_days"] == 0:
    styles.empty_state("No sales found",
                       "Nothing matches the selected dates, categories and suppliers. "
                       "Try widening the filters in the sidebar.")
    st.stop()

days = (date.fromisoformat(filters["end_date"]) - date.fromisoformat(filters["start_date"])).days + 1

# ---------------- KPI cards ----------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    styles.kpi_card("Revenue", styles.money(kpis["revenue"]), f"{days} days selected", styles.PRIMARY)
with c2:
    styles.kpi_card("Units sold", f"{kpis['units']:,}", f"{kpis['products']} products", styles.GREEN)
with c3:
    styles.kpi_card("Average daily revenue", styles.money(kpis["revenue"] / days),
                    "Revenue / days selected", styles.AMBER)
with c4:
    styles.kpi_card("Gross margin", f"{kpis['gross_margin_pct']:.1f}%",
                    "Price minus unit cost", styles.PURPLE)

tab_trends, tab_patterns, tab_products = st.tabs(["Trends", "Patterns", "Products"])

# ---------------- Tab 1: Trends ----------------
with tab_trends:
    styles.section("Monthly revenue and units")
    monthly = svc.get_monthly_revenue(**sales_filters)
    left, right = st.columns(2)
    with left:
        fig = px.line(monthly, x="month", y="revenue", markers=True, title="Revenue per month")
        fig.update_traces(line_color=styles.PRIMARY)
        fig.update_layout(xaxis_title=None, yaxis_title="Revenue")
        st.plotly_chart(styles.style_figure(fig), use_container_width=True)
    with right:
        fig = px.bar(monthly, x="month", y="units", title="Units per month")
        fig.update_traces(marker_color=styles.GREEN)
        fig.update_layout(xaxis_title=None, yaxis_title="Units")
        st.plotly_chart(styles.style_figure(fig), use_container_width=True)

    styles.section("Revenue by category over time")
    by_category = insights.get_category_monthly(**sales_filters)
    fig = px.line(by_category, x="month", y="revenue", color="category", markers=True)
    fig.update_layout(xaxis_title=None, yaxis_title="Revenue", legend_title_text="Category")
    st.plotly_chart(styles.style_figure(fig, height=420), use_container_width=True)

    styles.section("Category summary")
    summary = svc.get_category_summary(**sales_filters)
    st.dataframe(
        summary, hide_index=True, use_container_width=True,
        column_config={
            "category": "Category",
            "revenue": st.column_config.NumberColumn("Revenue", format="%.0f"),
            "units": st.column_config.NumberColumn("Units", format="%d"),
            "stockout_day_pct": st.column_config.NumberColumn("Stockout days %", format="%.1f"),
        },
    )

# ---------------- Tab 2: Patterns ----------------
with tab_patterns:
    left, right = st.columns(2)
    with left:
        styles.section("Average units by day of week")
        weekday = svc.get_weekday_pattern(**sales_filters)
        fig = px.bar(weekday, x="weekday", y="avg_units", text_auto=".1f")
        fig.update_traces(marker_color=styles.PRIMARY)
        fig.update_layout(xaxis_title=None, yaxis_title="Average units per product per day")
        st.plotly_chart(styles.style_figure(fig), use_container_width=True)
        busiest = weekday.loc[weekday["avg_units"].idxmax(), "weekday"]
        quietest = weekday.loc[weekday["avg_units"].idxmin(), "weekday"]
        st.caption(f"Busiest day: {busiest}. Quietest day: {quietest}.")

    with right:
        styles.section("Promotion effect on units sold")
        promo = insights.get_promotion_effect(**sales_filters)
        if promo.empty:
            styles.empty_state("No promotion comparison",
                               "The selected period needs both promotion days and normal days.")
        else:
            fig = px.bar(promo, x="category", y="uplift_pct", text_auto=".1f")
            fig.update_traces(marker_color=styles.GREEN)
            fig.update_layout(xaxis_title=None, yaxis_title="Extra units on promotion days (%)")
            st.plotly_chart(styles.style_figure(fig), use_container_width=True)

    styles.warn_box(
        "<b>How to read the promotion chart:</b> it compares average observed units on promotion days "
        "with normal days. Stockouts reduce observed sales, so the real promotion effect is probably "
        "larger than shown. Promotion days and normal days also fall in different seasons."
    )

# ---------------- Tab 3: Products ----------------
with tab_products:
    performance = svc.get_product_performance(**sales_filters)

    styles.section("Top and bottom products")
    metric_label = st.selectbox("Rank products by", ["Revenue", "Units", "Gross margin", "Margin %"])
    metric = {"Revenue": "revenue", "Units": "units",
              "Gross margin": "gross_margin", "Margin %": "margin_pct"}[metric_label]
    n = min(10, len(performance))
    left, right = st.columns(2)
    with left:
        top = performance.nlargest(n, metric).sort_values(metric)
        fig = px.bar(top, x=metric, y="product_name", orientation="h", title=f"Top {n}")
        fig.update_traces(marker_color=styles.GREEN)
        fig.update_layout(xaxis_title=metric_label, yaxis_title=None)
        st.plotly_chart(styles.style_figure(fig, height=420), use_container_width=True)
    with right:
        bottom = performance.nsmallest(n, metric).sort_values(metric, ascending=False)
        fig = px.bar(bottom, x=metric, y="product_name", orientation="h", title=f"Bottom {n}")
        fig.update_traces(marker_color=styles.RED)
        fig.update_layout(xaxis_title=metric_label, yaxis_title=None)
        st.plotly_chart(styles.style_figure(fig, height=420), use_container_width=True)

    styles.section("Product performance table")
    search = st.text_input("Search product name", placeholder="Type part of a product name")
    table = performance
    if search.strip():
        table = performance[performance["product_name"].str.contains(search.strip(), case=False, na=False)]

    if table.empty:
        styles.empty_state("No products match your search", "Try a different word.")
    else:
        st.dataframe(
            table[["product_name", "category", "revenue", "units", "gross_margin",
                   "margin_pct", "stockout_day_pct", "promotion_day_pct"]],
            hide_index=True, use_container_width=True,
            column_config={
                "product_name": "Product",
                "category": "Category",
                "revenue": st.column_config.NumberColumn("Revenue", format="%.0f"),
                "units": st.column_config.NumberColumn("Units", format="%d"),
                "gross_margin": st.column_config.NumberColumn("Gross margin", format="%.0f"),
                "margin_pct": st.column_config.NumberColumn("Margin %", format="%.1f"),
                "stockout_day_pct": st.column_config.ProgressColumn(
                    "Stockout days %", format="%.1f", min_value=0, max_value=100),
                "promotion_day_pct": st.column_config.NumberColumn("Promotion days %", format="%.1f"),
            },
        )
        st.download_button("Download this table (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="product_performance.csv", mime="text/csv")
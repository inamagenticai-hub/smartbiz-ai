"""SmartBiz AI - Inventory Monitoring page."""

import plotly.express as px
import streamlit as st

from app import styles
from app.filters import render_sidebar_filters
from src.services import analytics_service as svc
from src.services import inventory_insights as inv

styles.page_header("Inventory Monitoring",
                   "Stock health, shortage risk, overstock and smart reorder recommendations.")

filters = render_sidebar_filters()
product_filters = dict(categories=filters["categories"], suppliers=filters["suppliers"])

METHODS = {"28-day average (default)": "recent_avg", "ML forecast": "ml"}
method_label = st.radio("Demand estimate used for the calculations", list(METHODS), horizontal=True)
method = METHODS[method_label]

plan = svc.get_inventory_plan(method, **product_filters)
if plan.empty:
    styles.empty_state("No products found",
                       "No products match the selected category and supplier.")
    st.stop()

summary = svc.get_status_summary(method, **product_filters)
counts = summary["counts"]
st.caption(f"Stock levels are as of {summary['as_of_date']} (last day in the data). "
           "The date filter does not apply on this page.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    styles.kpi_card("Products needing action", f"{summary['urgent_products']} of {summary['total_products']}",
                    "Stockout, Critical or Reorder now", styles.AMBER)
with c2:
    styles.kpi_card("Stockout now", counts["Stockout"], "Products with zero stock", styles.RED)
with c3:
    styles.kpi_card("Overstocked", counts["Overstock"], "Stock above 1.5 x target level", styles.PURPLE)
with c4:
    styles.kpi_card("Recommended order cost", styles.money(summary["order_cost"]),
                    f"Current stock value {styles.money(summary['stock_value'])}", styles.PRIMARY)

STATUS_ORDER = {"Stockout": 0, "Critical": 1, "Reorder now": 2, "OK": 3, "Overstock": 4}

tab_status, tab_shortage, tab_over, tab_reorder = st.tabs(
    ["Stock status", "Shortage risk", "Overstock", "Reorder plan"])

# ---------------- Tab 1: stock status ----------------
with tab_status:
    left, right = st.columns([2, 3])
    with left:
        styles.section("Products per status")
        status_df = {"status": list(counts.keys()), "products": list(counts.values())}
        fig = px.bar(status_df, x="status", y="products", color="status",
                     color_discrete_map=styles.STATUS_COLORS, text="products")
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Products")
        st.plotly_chart(styles.style_figure(fig, height=400), use_container_width=True)
    with right:
        styles.section("Current stock vs reorder point (15 lowest days of cover)")
        low = plan.nsmallest(15, "days_of_cover")
        melted = low.melt(id_vars="product_name", value_vars=["current_stock", "reorder_point"],
                          var_name="Measure", value_name="Units")
        melted["Measure"] = melted["Measure"].map(
            {"current_stock": "Current stock", "reorder_point": "Reorder point"})
        fig = px.bar(melted, x="product_name", y="Units", color="Measure", barmode="group",
                     color_discrete_map={"Current stock": styles.PRIMARY, "Reorder point": styles.AMBER})
        fig.update_layout(xaxis_title=None, xaxis_tickangle=-40)
        st.plotly_chart(styles.style_figure(fig, height=400), use_container_width=True)

    styles.section("All products")
    chosen = st.multiselect("Show only these statuses", list(STATUS_ORDER), placeholder="All statuses")
    table = plan if not chosen else plan[plan["status"].isin(chosen)]
    if table.empty:
        styles.empty_state("No products with this status", "Choose another status or clear the selection.")
    else:
        st.dataframe(
            table[["product_name", "category", "status", "current_stock", "reorder_point",
                   "safety_stock", "avg_daily_demand", "days_of_cover", "lead_time_days"]],
            hide_index=True, use_container_width=True,
            column_config={
                "product_name": "Product", "category": "Category", "status": "Status",
                "current_stock": st.column_config.NumberColumn("Stock", format="%d"),
                "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
                "safety_stock": st.column_config.NumberColumn("Safety stock", format="%.0f"),
                "avg_daily_demand": st.column_config.NumberColumn("Daily demand", format="%.1f"),
                "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.1f"),
                "lead_time_days": st.column_config.NumberColumn("Lead time (days)", format="%d"),
            },
        )
    styles.info_box(
        "<b>Rules (not machine learning):</b> safety stock = 1.65 x demand std x sqrt(lead time) "
        "(about 95% service level). Reorder point = daily demand x lead time + safety stock. "
        "Critical = stock below lead-time demand. Overstock = stock above 1.5 x target level."
    )

# ---------------- Tab 2: shortage risk ----------------
with tab_shortage:
    projected = inv.get_projected_stockout(**product_filters)
    if projected.empty:
        styles.empty_state("No forecast available", "The forecast is missing for the selected products.")
    else:
        now = int((projected["outlook"] == "Out of stock now").sum())
        before = int((projected["outlook"] == "Runs out before delivery").sum())
        within = int((projected["outlook"] == "Runs out within 30 days").sum())
        a, b, c = st.columns(3)
        a.metric("Out of stock now", now)
        b.metric("Will run out before a new order arrives", before)
        c.metric("Run out later within 30 days", within)

        styles.section("Days until stockout (ML forecast demand vs current stock)")
        risky = projected[projected["days_until_stockout"].notna()]
        if risky.empty:
            styles.empty_state("No shortage expected", "No product runs out within the next 30 days.")
        else:
            chart_data = risky.sort_values("days_until_stockout", ascending=False)
            fig = px.bar(chart_data, x="days_until_stockout", y="product_name", orientation="h",
                         color="outlook",
                         color_discrete_map={"Out of stock now": styles.STATUS_COLORS["Stockout"],
                                             "Runs out before delivery": styles.STATUS_COLORS["Critical"],
                                             "Runs out within 30 days": styles.AMBER})
            fig.update_layout(xaxis_title="Days until stock is used up", yaxis_title=None,
                              legend_title_text="Outlook")
            st.plotly_chart(styles.style_figure(fig, height=max(380, 22 * len(chart_data))),
                            use_container_width=True)

        styles.section("Shortage table")
        st.dataframe(
            projected[["product_name", "category", "supplier", "current_stock",
                       "days_until_stockout", "lead_time_days", "outlook"]],
            hide_index=True, use_container_width=True,
            column_config={
                "product_name": "Product", "category": "Category", "supplier": "Supplier",
                "current_stock": st.column_config.NumberColumn("Stock", format="%d"),
                "days_until_stockout": st.column_config.NumberColumn("Days until stockout", format="%.0f"),
                "lead_time_days": st.column_config.NumberColumn("Lead time (days)", format="%d"),
                "outlook": "Outlook",
            },
        )
        styles.warn_box(
            "<b>How to read this:</b> days until stockout = first forecast day on which the cumulative "
            "ML demand passes today's stock. An empty value means stock lasts beyond 30 days. "
            "The forecast assumes no promotions, and stock already on order is unknown (treated as 0), "
            "so real shortages may be fewer than shown. This tab always uses the ML forecast."
        )

# ---------------- Tab 3: overstock ----------------
with tab_over:
    over = plan.copy()
    over["excess_units"] = (over["current_stock"] - over["target_stock_level"]).clip(lower=0)
    over["excess_value"] = over["excess_units"] * over["unit_cost"]
    flagged = over[over["status"] == "Overstock"]

    a, b, c = st.columns(3)
    a.metric("Overstocked products", len(flagged))
    b.metric("Products above target level", int((over["excess_units"] > 0).sum()))
    c.metric("Value above target level", styles.money(over["excess_value"].sum()))

    if flagged.empty:
        styles.info_box("No product is above 1.5 x its target stock level with the selected demand estimate. "
                        "In this synthetic dataset shortages are far more common than overstock.")
    else:
        styles.section("Overstocked products")
        st.dataframe(
            flagged[["product_name", "category", "current_stock", "target_stock_level",
                     "excess_units", "excess_value", "days_of_cover"]],
            hide_index=True, use_container_width=True,
            column_config={
                "product_name": "Product", "category": "Category",
                "current_stock": st.column_config.NumberColumn("Stock", format="%d"),
                "target_stock_level": st.column_config.NumberColumn("Target level", format="%.0f"),
                "excess_units": st.column_config.NumberColumn("Excess units", format="%.0f"),
                "excess_value": st.column_config.NumberColumn("Excess value", format="%.0f"),
                "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.1f"),
            },
        )

    styles.section("Products with the most days of cover")
    top_cover = over.nlargest(10, "days_of_cover").sort_values("days_of_cover")
    fig = px.bar(top_cover, x="days_of_cover", y="product_name", orientation="h", color="status",
                 color_discrete_map=styles.STATUS_COLORS)
    fig.update_layout(xaxis_title="Days of cover", yaxis_title=None, legend_title_text="Status")
    st.plotly_chart(styles.style_figure(fig, height=400), use_container_width=True)
    st.caption("Days of cover = current stock / average daily demand. "
               "This is a one-day snapshot; overstock can appear for a few days after a large delivery.")

# ---------------- Tab 4: reorder plan ----------------
with tab_reorder:
    orders = plan[plan["recommended_order_qty"] > 0].copy()
    if orders.empty:
        styles.empty_state("Nothing to reorder", "No product needs an order with the selected filters.")
    else:
        orders["priority"] = orders["status"].map(STATUS_ORDER)
        orders = orders.sort_values(["priority", "days_of_cover"])

        a, b, c = st.columns(3)
        a.metric("Products to order", len(orders))
        b.metric("Units to order", f"{int(orders['recommended_order_qty'].sum()):,}")
        c.metric("Order cost", styles.money(orders["order_cost"].sum()))

        styles.section("Reorder recommendations (most urgent first)")
        st.dataframe(
            orders[["product_name", "supplier", "status", "current_stock", "reorder_point",
                    "target_stock_level", "recommended_order_qty", "order_cost", "lead_time_days"]],
            hide_index=True, use_container_width=True,
            column_config={
                "product_name": "Product", "supplier": "Supplier", "status": "Status",
                "current_stock": st.column_config.NumberColumn("Stock", format="%d"),
                "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
                "target_stock_level": st.column_config.NumberColumn("Target level", format="%.0f"),
                "recommended_order_qty": st.column_config.NumberColumn("Order quantity", format="%d"),
                "order_cost": st.column_config.NumberColumn("Order cost", format="%.0f"),
                "lead_time_days": st.column_config.NumberColumn("Lead time (days)", format="%d"),
            },
        )
        st.download_button("Download reorder plan (CSV)", orders.drop(columns=["priority"]).to_csv(index=False).encode("utf-8"),
                           file_name=f"reorder_plan_{method}.csv", mime="text/csv")

        styles.section("Order cost by supplier")
        by_supplier = (orders.groupby("supplier")
                       .agg(products=("product_id", "count"),
                            units=("recommended_order_qty", "sum"),
                            order_cost=("order_cost", "sum"))
                       .sort_values("order_cost", ascending=False).reset_index())
        left, right = st.columns([2, 3])
        with left:
            st.dataframe(by_supplier, hide_index=True, use_container_width=True,
                         column_config={
                             "supplier": "Supplier", "products": "Products",
                             "units": st.column_config.NumberColumn("Units", format="%d"),
                             "order_cost": st.column_config.NumberColumn("Order cost", format="%.0f"),
                         })
        with right:
            fig = px.bar(by_supplier.sort_values("order_cost"), x="order_cost", y="supplier", orientation="h")
            fig.update_traces(marker_color=styles.PRIMARY)
            fig.update_layout(xaxis_title="Order cost", yaxis_title=None)
            st.plotly_chart(styles.style_figure(fig, height=340), use_container_width=True)

    styles.info_box(
        "<b>How the quantity is chosen:</b> order quantity = target stock level minus current stock, where "
        "target level = daily demand x (lead time + 14 days) + safety stock. Only Stockout, Critical and "
        "Reorder now products get an order. Stock already on order is unknown, so these quantities may be "
        "higher than needed. Data is <b>synthetic</b>."
    )
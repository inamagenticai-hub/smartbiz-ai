"""
SmartBiz AI - Business report builder.

Each report is a dictionary {sheet name: dataframe}. Reports are built only
from the analytics service (database), so every number is data-driven.
"""

import io

import pandas as pd

from src.services import analytics_service as svc
from src.services import inventory_insights as inv

NOTES = [
    "SmartBiz AI report",
    "Data is SYNTHETIC (computer generated), not real business data.",
    "Stock levels are as of the last day in the data. Stock already on order is unknown (treated as 0).",
    "Forecast assumptions: no promotions, price = median of last 28 days, no future stockouts.",
    "In backtesting, the 28-day average beat the ML forecast on 7/14/30-day totals; ML was better for the next single day.",
    "Revenue forecast is an estimate: forecast units x recent median price.",
]


def _notes_sheet(extra=None):
    lines = NOTES + (extra or [])
    return pd.DataFrame({"Notes": lines})


def _round(df):
    return df.round(2)


def sales_report(start_date, end_date, categories=None, suppliers=None):
    filters = dict(start_date=start_date, end_date=end_date,
                   categories=categories, suppliers=suppliers)
    kpis = svc.get_kpis(**filters)
    kpi_table = pd.DataFrame({
        "Measure": ["Period start", "Period end", "Revenue", "Units sold", "Gross margin",
                    "Gross margin %", "Stockout days %", "Products"],
        "Value": [start_date, end_date, round(kpis["revenue"]), kpis["units"],
                  round(kpis["gross_margin"]), round(kpis["gross_margin_pct"], 2),
                  round(kpis["stockout_day_pct"], 2), kpis["products"]],
    })
    return {
        "KPIs": kpi_table,
        "Monthly revenue": _round(svc.get_monthly_revenue(**filters)),
        "Categories": _round(svc.get_category_summary(**filters)),
        "Top 10 products": _round(svc.get_product_performance(**filters).head(10)),
        "All products": _round(svc.get_product_performance(**filters)),
        "Notes": _notes_sheet(),
    }


def inventory_report(method="recent_avg", categories=None, suppliers=None):
    plan = svc.get_inventory_plan(method, categories, suppliers)
    summary = svc.get_status_summary(method, categories, suppliers)
    status_table = pd.DataFrame({"Status": list(summary["counts"]),
                                 "Products": list(summary["counts"].values())})
    orders = plan[plan["recommended_order_qty"] > 0]
    shortage = inv.get_projected_stockout(categories, suppliers)
    return {
        "Status summary": status_table,
        "Stock plan": _round(plan),
        "Reorder plan": _round(orders),
        "Shortage risk": _round(shortage) if not shortage.empty else pd.DataFrame(),
        "Notes": _notes_sheet([f"Demand method used: {method}",
                               f"Stock as of: {summary['as_of_date']}"]),
    }


def forecast_report(categories=None, suppliers=None):
    forecast = svc.get_revenue_forecast(categories, suppliers)
    comparison = svc.get_forecast_vs_recent(categories, suppliers)
    by_category = pd.DataFrame()
    if not forecast.empty:
        by_category = (forecast.groupby("category")
                       .agg(forecast_units=("forecast_units", "sum"),
                            forecast_revenue_estimate=("forecast_revenue", "sum"))
                       .reset_index())
    return {
        "Forecast vs last 30 days": _round(comparison),
        "By category": _round(by_category),
        "Daily forecast": _round(forecast),
        "Notes": _notes_sheet(),
    }


def to_excel_bytes(report):
    """Write a report (dict of dataframes) to an in-memory .xlsx file."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in report.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            sheet = writer.sheets[name[:31]]
            for column_cells in sheet.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in column_cells)
                sheet.column_dimensions[column_cells[0].column_letter].width = min(max(width + 2, 10), 60)
    return buffer.getvalue()
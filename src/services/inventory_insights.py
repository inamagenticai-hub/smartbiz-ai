"""
SmartBiz AI - Extra inventory queries for the Inventory Monitoring page.

Projected stockout uses the 30-day ML forecast stored in the database.
Assumption: stock already on order is unknown (treated as 0).
"""

import numpy as np
import pandas as pd

from src.services.analytics_service import get_forecast, get_inventory_plan


def get_projected_stockout(categories=None, suppliers=None):
    """
    For every product: on which forecast day does cumulative ML demand pass
    the current stock? (NaN = not within the next 30 days)
    """
    plan = get_inventory_plan("recent_avg", categories, suppliers)
    forecast = get_forecast(categories, suppliers)
    if plan.empty or forecast.empty:
        return pd.DataFrame()

    forecast = forecast.sort_values(["product_id", "forecast_date"]).copy()
    forecast["day"] = forecast.groupby("product_id").cumcount() + 1
    forecast["cumulative_units"] = forecast.groupby("product_id")["forecast_units"].cumsum()
    forecast["current_stock"] = forecast["product_id"].map(plan.set_index("product_id")["current_stock"])

    runs_out = forecast[forecast["cumulative_units"] >= forecast["current_stock"]]
    first_day = runs_out.groupby("product_id")["day"].min()

    result = plan[["product_id", "product_name", "category", "supplier",
                   "current_stock", "lead_time_days", "status"]].copy()
    result["days_until_stockout"] = result["product_id"].map(first_day).astype(float)
    result.loc[result["current_stock"] == 0, "days_until_stockout"] = 0.0

    days = result["days_until_stockout"]
    conditions = [
        days == 0,
        days < result["lead_time_days"],
        days.notna(),
    ]
    labels = ["Out of stock now", "Runs out before delivery", "Runs out within 30 days"]
    result["outlook"] = np.select(conditions, labels, default="Not within 30 days")
    return result.sort_values(["days_until_stockout", "product_name"], na_position="last").reset_index(drop=True)
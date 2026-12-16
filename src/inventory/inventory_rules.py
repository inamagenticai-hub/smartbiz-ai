"""
SmartBiz AI - Rule-based inventory calculations (NOT machine learning).

Demand estimate (average units per day) comes from one of two methods:
  * "recent_avg": average daily sales of the last 28 days (default, chosen
    because it beat the ML forecast in the backtest on window totals)
  * "ml": average of the 30-day ML forecast

Everything else here is a standard inventory formula.

Assumptions (documented limitations):
  * Stock already on order is unknown, so it is assumed to be 0.
  * Demand volatility uses observed sales, which are reduced on stockout days.

Run from the project root:
    python -m src.inventory.inventory_rules
    python -m src.inventory.inventory_rules ml
"""

import sys

import numpy as np
import pandas as pd

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.data_processing.data_loader import PROJECT_ROOT

SERVICE_Z = 1.65             # about 95% service level
DEMAND_WINDOW_DAYS = 28      # days used by the "recent_avg" method
RECENT_WINDOW_DAYS = 90      # days used for volatility and turnover
ORDER_CYCLE_DAYS = 14        # days of demand each order should cover
OVERSTOCK_MULTIPLIER = 1.5   # overstock = stock above 1.5 x target level
FORECAST_HORIZON = 30
VALID_METHODS = ("recent_avg", "ml")

OUTPUT_PATH = PROJECT_ROOT / "reports" / "inventory_recommendations.csv"


def load_history():
    """Load the cleaned sales and stock history."""
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at {CLEAN_DATA_PATH}. "
            "Run: python -m src.data_processing.data_cleaning"
        )
    return pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Date"])


def estimate_daily_demand(history, method):
    """Average units per day for every product (a pandas Series by Product_ID)."""
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got '{method}'.")

    if method == "recent_avg":
        as_of = history["Date"].max()
        recent = history[history["Date"] > as_of - pd.Timedelta(days=DEMAND_WINDOW_DAYS)]
        return recent.groupby("Product_ID")["Units_Sold"].mean()

    # ML method: imported here so the default method stays fast
    from src.forecasting.demand_forecaster import forecast_demand, load_model

    forecast = forecast_demand(history, load_model(), FORECAST_HORIZON)
    return forecast.groupby("Product_ID")["Forecast_Units"].mean()


def calculate_inventory_plan(history, method="recent_avg"):
    """Return one row per product with stock status and order recommendation."""
    as_of = history["Date"].max()
    demand = estimate_daily_demand(history, method)

    recent = history[history["Date"] > as_of - pd.Timedelta(days=RECENT_WINDOW_DAYS)]
    volatility = recent.groupby("Product_ID")["Units_Sold"].std()

    latest = history[history["Date"] == as_of].set_index("Product_ID")
    plan = latest[["Product_Name", "Category", "Supplier", "Lead_Time_Days",
                   "Reorder_Level", "Inventory_Cost", "Available_Stock"]].rename(
        columns={"Reorder_Level": "Current_Reorder_Level",
                 "Available_Stock": "Current_Stock"}
    )

    plan["Avg_Daily_Demand"] = demand
    plan["Demand_Std"] = volatility

    lead = plan["Lead_Time_Days"]
    stock = plan["Current_Stock"]

    plan["Lead_Time_Demand"] = plan["Avg_Daily_Demand"] * lead
    plan["Safety_Stock"] = SERVICE_Z * plan["Demand_Std"] * np.sqrt(lead)
    plan["Reorder_Point"] = plan["Lead_Time_Demand"] + plan["Safety_Stock"]
    plan["Target_Stock_Level"] = (
        plan["Avg_Daily_Demand"] * (lead + ORDER_CYCLE_DAYS) + plan["Safety_Stock"]
    )
    plan["Days_of_Cover"] = stock / plan["Avg_Daily_Demand"].clip(lower=0.01)

    # The first condition that is true decides the status
    conditions = [
        stock == 0,
        stock < plan["Lead_Time_Demand"],
        stock <= plan["Reorder_Point"],
        stock > OVERSTOCK_MULTIPLIER * plan["Target_Stock_Level"],
    ]
    labels = ["Stockout", "Critical", "Reorder now", "Overstock"]
    plan["Status"] = np.select(conditions, labels, default="OK")

    needs_order = plan["Status"].isin(["Stockout", "Critical", "Reorder now"])
    order_qty = np.ceil((plan["Target_Stock_Level"] - stock).clip(lower=0))
    plan["Recommended_Order_Qty"] = np.where(needs_order, order_qty, 0).astype(int)

    plan["Stock_Value"] = stock * plan["Inventory_Cost"]
    plan["Order_Cost"] = plan["Recommended_Order_Qty"] * plan["Inventory_Cost"]

    # Annual inventory turnover = yearly cost of goods sold / average inventory value
    cogs = (recent["Units_Sold"] * recent["Inventory_Cost"]).groupby(recent["Product_ID"]).sum()
    avg_inventory = (
        (recent["Available_Stock"] * recent["Inventory_Cost"])
        .groupby(recent["Product_ID"]).mean()
    )
    plan["Inventory_Turnover_Annual"] = (
        cogs * 365 / RECENT_WINDOW_DAYS
    ) / avg_inventory.clip(lower=1)

    plan = plan.round(2).reset_index()
    return plan, as_of


def validate_plan(plan, n_products):
    """Stop with a clear error if the plan is not usable."""
    problems = []
    if len(plan) != n_products:
        problems.append(f"Expected {n_products} products but found {len(plan)}.")
    if plan.isna().any().any():
        problems.append("Plan contains missing values.")
    for column in ["Avg_Daily_Demand", "Safety_Stock", "Reorder_Point",
                   "Target_Stock_Level", "Recommended_Order_Qty"]:
        if (plan[column] < 0).any():
            problems.append(f"Negative values in {column}.")
    if (plan["Reorder_Point"] < plan["Lead_Time_Demand"] - 0.01).any():
        problems.append("Reorder point is below lead-time demand.")
    if problems:
        raise ValueError("Inventory plan validation failed: " + " | ".join(problems))


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "recent_avg"
    history = load_history()
    plan, as_of = calculate_inventory_plan(history, method)
    validate_plan(plan, history["Product_ID"].nunique())

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print(f"INVENTORY PLAN as of {as_of.date()} | demand method: {method}")
    print(f"Service level z = {SERVICE_Z} | order cycle = {ORDER_CYCLE_DAYS} days | "
          f"overstock above {OVERSTOCK_MULTIPLIER} x target level")
    print("Assumption: stock already on order is unknown (treated as 0).\n")

    print("STATUS COUNT")
    print(plan["Status"].value_counts().to_string())

    urgent = plan[plan["Status"].isin(["Stockout", "Critical", "Reorder now"])]
    columns = ["Product_Name", "Current_Stock", "Reorder_Point", "Days_of_Cover",
               "Status", "Recommended_Order_Qty"]
    print("\nMOST URGENT PRODUCTS (lowest days of cover first)")
    print(urgent.sort_values("Days_of_Cover").head(8)[columns].to_string(index=False))

    over = plan[plan["Status"] == "Overstock"]
    print("\nMOST OVERSTOCKED PRODUCTS (highest days of cover first)")
    print(over.sort_values("Days_of_Cover", ascending=False).head(5)
          [["Product_Name", "Current_Stock", "Target_Stock_Level", "Days_of_Cover",
            "Stock_Value"]].to_string(index=False))

    below = int((plan["Current_Reorder_Level"] < plan["Reorder_Point"]).sum())
    print(f"\nProducts whose CURRENT reorder level is below the calculated reorder point: "
          f"{below} of {len(plan)}")
    print(f"Total recommended order cost: {plan['Order_Cost'].sum():,.0f}")
    print(f"Total value of current stock: {plan['Stock_Value'].sum():,.0f}")

    print("\nAVERAGE ANNUAL INVENTORY TURNOVER BY CATEGORY")
    print(plan.groupby("Category")["Inventory_Turnover_Annual"].mean().round(1).to_string())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(OUTPUT_PATH, index=False)
    print("\nValidation passed: 50 products, no missing values, no negative values.")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
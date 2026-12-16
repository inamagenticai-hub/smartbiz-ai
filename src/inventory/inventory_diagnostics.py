"""
SmartBiz AI - Inventory diagnostics.

1. Overstock over time: for the last 90 days, how often was each product
   above the overstock limit (1.5 x target stock level)? The target level
   comes from the current inventory plan and is used as a fixed yardstick.
2. Demand method comparison: inventory plan with "recent_avg" demand versus
   the plan with "ml" demand.

Run from the project root:
    python -m src.inventory.inventory_diagnostics
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.inventory.inventory_rules import (
    OVERSTOCK_MULTIPLIER,
    RECENT_WINDOW_DAYS,
    calculate_inventory_plan,
    load_history,
)

OUTPUT_PATH = PROJECT_ROOT / "reports" / "inventory_method_comparison.csv"


def overstock_over_time(history, plan):
    """Share of recent days each product was overstocked or out of stock."""
    as_of = history["Date"].max()
    recent = history[history["Date"] > as_of - pd.Timedelta(days=RECENT_WINDOW_DAYS)].copy()

    plan_indexed = plan.set_index("Product_ID")
    recent["Target"] = recent["Product_ID"].map(plan_indexed["Target_Stock_Level"])
    recent["Overstock_Day"] = recent["Available_Stock"] > OVERSTOCK_MULTIPLIER * recent["Target"]
    recent["Stockout_Day"] = recent["Available_Stock"] == 0

    summary = recent.groupby(["Product_ID", "Product_Name"]).agg(
        Overstock_Days_Pct=("Overstock_Day", "mean"),
        Stockout_Days_Pct=("Stockout_Day", "mean"),
        Avg_Stock=("Available_Stock", "mean"),
    )
    summary[["Overstock_Days_Pct", "Stockout_Days_Pct"]] *= 100
    summary["Avg_Days_of_Cover"] = (
        summary["Avg_Stock"] / plan_indexed["Avg_Daily_Demand"].reindex(
            summary.index.get_level_values("Product_ID")).to_numpy().clip(min=0.01)
    )
    return summary.round(1).reset_index()


def compare_methods(history):
    """Build the plan with both demand methods and put them side by side."""
    plan_avg, _ = calculate_inventory_plan(history, "recent_avg")
    plan_ml, _ = calculate_inventory_plan(history, "ml")

    columns = ["Product_ID", "Avg_Daily_Demand", "Status", "Recommended_Order_Qty", "Order_Cost"]
    merged = plan_avg[["Product_Name", "Category"] + columns].merge(
        plan_ml[columns], on="Product_ID", suffixes=("_Avg", "_ML")
    )
    merged["Demand_ML_vs_Avg_%"] = (
        (merged["Avg_Daily_Demand_ML"] / merged["Avg_Daily_Demand_Avg"] - 1) * 100
    ).round(1)
    return plan_avg, merged


def main():
    history = load_history()
    print("Building inventory plans (the ML method takes a short while)...\n")
    plan_avg, comparison = compare_methods(history)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    # ---- Part 1: overstock over time ----
    over = overstock_over_time(history, plan_avg)
    print(f"1. OVERSTOCK AND STOCKOUT OVER THE LAST {RECENT_WINDOW_DAYS} DAYS "
          f"(overstock = stock above {OVERSTOCK_MULTIPLIER} x target level)")
    print(f"Products with at least 1 overstock day : {int((over['Overstock_Days_Pct'] > 0).sum())} of {len(over)}")
    print(f"Products overstocked on 20%+ of days   : {int((over['Overstock_Days_Pct'] >= 20).sum())} of {len(over)}")
    print(f"Products with at least 1 stockout day  : {int((over['Stockout_Days_Pct'] > 0).sum())} of {len(over)}")
    print(f"Products out of stock on 20%+ of days  : {int((over['Stockout_Days_Pct'] >= 20).sum())} of {len(over)}")
    print("\nTop 5 by share of overstock days:")
    print(over.sort_values("Overstock_Days_Pct", ascending=False).head(5)
          [["Product_Name", "Overstock_Days_Pct", "Stockout_Days_Pct", "Avg_Days_of_Cover"]]
          .to_string(index=False))
    print("\nAverage days of cover (over the last 90 days), all products:")
    print(over["Avg_Days_of_Cover"].describe().round(1).to_string())

    # ---- Part 2: demand method comparison ----
    print("\n2. STATUS COUNTS: recent_avg demand vs ML demand")
    status_table = pd.concat(
        [comparison["Status_Avg"].value_counts().rename("recent_avg"),
         comparison["Status_ML"].value_counts().rename("ml")], axis=1
    ).fillna(0).astype(int)
    print(status_table.to_string())

    changed = comparison[comparison["Status_Avg"] != comparison["Status_ML"]]
    print(f"\nProducts whose status changes with the ML method: {len(changed)} of {len(comparison)}")

    print("\nML daily demand vs recent-average daily demand (percent difference):")
    print(comparison["Demand_ML_vs_Avg_%"].describe().round(1).to_string())

    print("\nBiggest differences (ML demand vs recent average):")
    biggest = comparison.reindex(
        comparison["Demand_ML_vs_Avg_%"].abs().sort_values(ascending=False).index
    ).head(5)
    print(biggest[["Product_Name", "Avg_Daily_Demand_Avg", "Avg_Daily_Demand_ML",
                   "Demand_ML_vs_Avg_%"]].to_string(index=False))

    print(f"\nTotal recommended order cost, recent_avg : {comparison['Order_Cost_Avg'].sum():,.0f}")
    print(f"Total recommended order cost, ml         : {comparison['Order_Cost_ML'].sum():,.0f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
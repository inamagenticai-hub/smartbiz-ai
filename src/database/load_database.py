"""
SmartBiz AI - Load the project data into the SQLite database.

Sources:
    data/processed/smartbiz_clean.csv            -> products, daily_sales
    reports/demand_forecast_next_30_days.csv     -> demand_forecasts
    reports/inventory_recommendations.csv        -> inventory_recommendations (recent_avg)
    inventory plan built with method "ml"        -> inventory_recommendations (ml)

Run from the project root:
    python -m src.database.load_database
"""

import pandas as pd

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.database.db_manager import DB_PATH, TABLES, create_schema, get_connection
from src.forecasting.demand_forecaster import FORECAST_PATH
from src.inventory.inventory_rules import calculate_inventory_plan, load_history

DATE_FORMAT = "%Y-%m-%d"


def check_inputs():
    for path in (CLEAN_DATA_PATH, FORECAST_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")


def build_products(history):
    products = (
        history.sort_values("Date")
        .groupby("Product_ID")
        .tail(1)[["Product_ID", "Product_Name", "Category", "Supplier",
                  "Lead_Time_Days", "Inventory_Cost"]]
        .sort_values("Product_ID")
    )
    return products.rename(columns={
        "Product_ID": "product_id", "Product_Name": "product_name",
        "Category": "category", "Supplier": "supplier",
        "Lead_Time_Days": "lead_time_days", "Inventory_Cost": "unit_cost",
    })


def build_sales(history):
    sales = history[["Date", "Product_ID", "Units_Sold", "Unit_Price", "Revenue",
                     "Available_Stock", "Promotion"]].copy()
    sales["Date"] = sales["Date"].dt.strftime(DATE_FORMAT)
    return sales.rename(columns={
        "Date": "sale_date", "Product_ID": "product_id", "Units_Sold": "units_sold",
        "Unit_Price": "unit_price", "Revenue": "revenue",
        "Available_Stock": "available_stock", "Promotion": "promotion",
    })


def build_forecasts():
    forecast = pd.read_csv(FORECAST_PATH, parse_dates=["Date"])
    forecast["Date"] = forecast["Date"].dt.strftime(DATE_FORMAT)
    return forecast[["Date", "Product_ID", "Forecast_Units"]].rename(columns={
        "Date": "forecast_date", "Product_ID": "product_id",
        "Forecast_Units": "forecast_units",
    })


def build_recommendations(history):
    frames = []
    for method in ("recent_avg", "ml"):
        plan, as_of = calculate_inventory_plan(history, method)
        plan["demand_method"] = method
        plan["as_of_date"] = as_of.strftime(DATE_FORMAT)
        frames.append(plan)
    plans = pd.concat(frames, ignore_index=True)

    columns = {
        "Product_ID": "product_id", "demand_method": "demand_method",
        "as_of_date": "as_of_date", "Current_Stock": "current_stock",
        "Current_Reorder_Level": "current_reorder_level",
        "Avg_Daily_Demand": "avg_daily_demand", "Demand_Std": "demand_std",
        "Lead_Time_Demand": "lead_time_demand", "Safety_Stock": "safety_stock",
        "Reorder_Point": "reorder_point", "Target_Stock_Level": "target_stock_level",
        "Days_of_Cover": "days_of_cover", "Status": "status",
        "Recommended_Order_Qty": "recommended_order_qty",
        "Stock_Value": "stock_value", "Order_Cost": "order_cost",
        "Inventory_Turnover_Annual": "inventory_turnover_annual",
    }
    return plans[list(columns)].rename(columns=columns)


def main():
    check_inputs()
    history = load_history()

    tables = {
        "products": build_products(history),
        "daily_sales": build_sales(history),
        "demand_forecasts": build_forecasts(),
        "inventory_recommendations": build_recommendations(history),
    }

    with get_connection() as conn:
        create_schema(conn)
        for name in TABLES:  # parents first, because of foreign keys
            tables[name].to_sql(name, conn, if_exists="append", index=False)

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"Foreign key violations found: {violations[:3]}")

        print("DATABASE LOADED")
        print("-" * 50)
        for name in TABLES:
            count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            expected = len(tables[name])
            if count != expected:
                raise RuntimeError(f"{name}: expected {expected} rows but database has {count}.")
            print(f"{name:28s}: {count:>6} rows")

        revenue_db = conn.execute("SELECT SUM(revenue) FROM daily_sales").fetchone()[0]
        revenue_csv = history["Revenue"].sum()
        print("-" * 50)
        print(f"Total revenue in database : {revenue_db:,.0f}")
        print(f"Total revenue in CSV      : {revenue_csv:,.0f}")
        if abs(revenue_db - revenue_csv) > 1:
            raise RuntimeError("Revenue in database does not match the CSV.")

    print("Validation passed: row counts match, revenue matches, no foreign key violations.")
    print(f"Database file: {DB_PATH}")


if __name__ == "__main__":
    main()
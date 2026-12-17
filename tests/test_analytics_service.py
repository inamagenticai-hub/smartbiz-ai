"""
Checks that the analytics service returns correct, consistent numbers.

Run from the project root:
    python -m tests.test_analytics_service
"""

import pandas as pd

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.services import analytics_service as svc

checks = []


def check(name, condition, detail=""):
    checks.append((name, bool(condition)))
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def main():
    csv = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Date"])
    options = svc.get_filter_options()

    check("database is ready", svc.database_ready())
    check("5 categories, 8 suppliers",
          len(options["categories"]) == 5 and len(options["suppliers"]) == 8)

    # KPIs must match the CSV exactly
    kpis = svc.get_kpis()
    check("total revenue matches CSV", abs(kpis["revenue"] - csv["Revenue"].sum()) < 1,
          f"({kpis['revenue']:,.0f})")
    check("total units match CSV", kpis["units"] == int(csv["Units_Sold"].sum()),
          f"({kpis['units']:,})")
    csv_stockout = (csv["Available_Stock"] == 0).mean() * 100
    check("stockout % matches CSV", abs(kpis["stockout_day_pct"] - csv_stockout) < 0.01,
          f"({kpis['stockout_day_pct']:.2f}%)")

    # Filters must change the numbers correctly
    grocery = svc.get_kpis(categories=["Grocery"])
    csv_grocery = csv[csv["Category"] == "Grocery"]["Revenue"].sum()
    check("category filter matches CSV", abs(grocery["revenue"] - csv_grocery) < 1,
          f"({grocery['revenue']:,.0f})")

    y2025 = svc.get_kpis(start_date="2025-01-01", end_date="2025-12-31")
    csv_2025 = csv[csv["Date"].dt.year == 2025]["Revenue"].sum()
    check("date filter matches CSV", abs(y2025["revenue"] - csv_2025) < 1,
          f"({y2025['revenue']:,.0f})")

    empty = svc.get_kpis(start_date="2030-01-01")
    check("empty filter result is handled", empty["revenue"] == 0 and empty["units"] == 0)

    # Summaries must add up
    monthly = svc.get_monthly_revenue()
    check("24 months, revenue adds up",
          len(monthly) == 24 and abs(monthly["revenue"].sum() - kpis["revenue"]) < 1)
    categories = svc.get_category_summary()
    check("category summary adds up", abs(categories["revenue"].sum() - kpis["revenue"]) < 1)
    products = svc.get_product_performance()
    check("50 products, revenue adds up",
          len(products) == 50 and abs(products["revenue"].sum() - kpis["revenue"]) < 1)
    weekday = svc.get_weekday_pattern()
    check("7 weekdays", len(weekday) == 7)

    # Inventory
    for method in svc.VALID_METHODS:
        plan = svc.get_inventory_plan(method)
        summary = svc.get_status_summary(method)
        check(f"inventory plan ({method}) has 50 products", len(plan) == 50)
        check(f"status counts add up ({method})",
              sum(summary["counts"].values()) == summary["total_products"] == 50,
              f"{summary['counts']}")
    check("recent_avg order cost is 10,515,069",
          round(svc.get_status_summary("recent_avg")["order_cost"]) == 10515069)
    try:
        svc.get_inventory_plan("wrong_method")
        check("invalid method is rejected", False)
    except ValueError:
        check("invalid method is rejected", True)

    # Forecasts
    forecast = svc.get_forecast()
    check("forecast has 1500 rows (50 x 30)", len(forecast) == 1500)
    revenue_forecast = svc.get_revenue_forecast()
    check("revenue forecast has no missing values",
          not revenue_forecast["forecast_revenue"].isna().any(),
          f"(next 30 days estimate: {revenue_forecast['forecast_revenue'].sum():,.0f})")
    comparison = svc.get_forecast_vs_recent()
    check("forecast vs recent has 50 products", len(comparison) == 50)
    beverages = svc.get_forecast(categories=["Beverages"])
    check("forecast category filter works", len(beverages) == 300)

    failed = [name for name, ok in checks if not ok]
    print("-" * 60)
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed.")
    if failed:
        raise SystemExit("FAILED: " + ", ".join(failed))
    print("All checks passed.")


if __name__ == "__main__":
    main()
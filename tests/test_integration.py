"""
SmartBiz AI - End-to-end integration check.

Checks that every layer works together: files, trained model, database,
service layer, report builder and dashboard pages.

Run from the project root:
    python -m tests.test_integration
"""

import io
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS
from src.services import analytics_service as svc
from src.services import forecast_insights as fi
from src.services import inventory_insights as inv
from src.services import report_builder as rb

checks = []


def check(name, condition, detail=""):
    checks.append((name, bool(condition)))
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def main():
    # 1. Required files
    required = [
        "data/raw/smartbiz_inventory_sales_raw.csv",
        "data/processed/smartbiz_clean.csv",
        "data/processed/smartbiz_features.csv",
        "data/smartbiz.db",
        "models/xgboost_demand_model.joblib",
        "models/model_metadata.json",
        "reports/demand_forecast_next_30_days.csv",
        "reports/backtest_window_totals.csv",
        "assets/logo.svg",
        "app/main.py",
    ]
    for relative in required:
        check(f"file exists: {relative}", (PROJECT_ROOT / relative).exists())

    page_files = ["executive_dashboard", "sales_analysis", "demand_forecasting",
                  "inventory_monitoring", "reports"]
    for page in page_files:
        path = PROJECT_ROOT / "app" / "pages" / f"{page}.py"
        check(f"page compiles: {page}",
              path.exists() and compile(path.read_text(encoding="utf-8"), str(path), "exec"))

    # 2. Model loads and predicts from real feature rows
    model = joblib.load(PROJECT_ROOT / "models" / "xgboost_demand_model.joblib")
    metadata = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    check("metadata features match code", metadata["features"] == FEATURE_COLUMNS)
    features = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "smartbiz_features.csv").tail(200)
    predictions = model.predict(features[FEATURE_COLUMNS])
    check("model predicts 200 rows, no NaN", len(predictions) == 200 and not pd.isna(predictions).any())

    # 3. Database and service layer
    check("database ready", svc.database_ready())
    kpis = svc.get_kpis()
    check("revenue 828,812,539", round(kpis["revenue"]) == 828812539)
    check("50 products", kpis["products"] == 50)
    for method in svc.VALID_METHODS:
        check(f"inventory plan {method}: 50 rows", len(svc.get_inventory_plan(method)) == 50)

    # 4. Shortage and forecast insights
    shortage = inv.get_projected_stockout()
    check("shortage table has 50 products", len(shortage) == 50)
    history, forecast = fi.get_total_daily_history_and_forecast()
    check("forecast totals: 30 days", len(forecast) == 30 and len(history) == 90)

    # 5. Every report builds, exports to valid Excel and is not empty
    reports = {
        "sales": rb.sales_report("2024-01-01", "2025-12-31"),
        "inventory (recent_avg)": rb.inventory_report("recent_avg"),
        "inventory (ml)": rb.inventory_report("ml"),
        "forecast": rb.forecast_report(),
    }
    for name, report in reports.items():
        data = rb.to_excel_bytes(report)
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        check(f"report '{name}' exports to Excel", len(sheets) == len(report) and len(data) > 3000,
              f"({len(sheets)} sheets)")
    check("reorder plan has 30 rows (recent_avg)", len(reports["inventory (recent_avg)"]["Reorder plan"]) == 30)
    check("daily forecast sheet has 1500 rows", len(reports["forecast"]["Daily forecast"]) == 1500)

    # 6. Error handling
    check("empty filters give zero KPIs", svc.get_kpis(start_date="2030-01-01")["product_days"] == 0)
    try:
        svc.get_inventory_plan("bad")
        check("bad method rejected", False)
    except ValueError:
        check("bad method rejected", True)

    failed = [name for name, ok in checks if not ok]
    print("-" * 60)
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed.")
    if failed:
        raise SystemExit("FAILED: " + ", ".join(failed))
    print("All checks passed.")


if __name__ == "__main__":
    main()
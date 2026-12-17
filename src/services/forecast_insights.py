"""
SmartBiz AI - Queries for the Demand Forecasting page.

Backtest results are read from the CSV files created in Phase 10
(reports/backtest_by_horizon.csv and reports/backtest_window_totals.csv).
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.services.analytics_service import _query

HORIZON_PATH = PROJECT_ROOT / "reports" / "backtest_by_horizon.csv"
WINDOW_PATH = PROJECT_ROOT / "reports" / "backtest_window_totals.csv"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def get_product_history(product_id, days=90):
    """Daily sales of one product for the last `days` days."""
    return _query(
        """
        SELECT sale_date, units_sold, available_stock, promotion
        FROM daily_sales
        WHERE product_id = ?
          AND sale_date > date((SELECT MAX(sale_date) FROM daily_sales), ?)
        ORDER BY sale_date
        """,
        (product_id, f"-{int(days)} days"),
    )


def get_product_forecast(product_id):
    """30-day ML forecast of one product."""
    return _query(
        """
        SELECT forecast_date, forecast_units
        FROM demand_forecasts WHERE product_id = ? ORDER BY forecast_date
        """,
        (product_id,),
    )


def get_total_daily_history_and_forecast(categories=None, suppliers=None, days=90):
    """Total units per day (all selected products): recent history and forecast."""
    from src.services.analytics_service import _product_filter

    clauses, params = _product_filter(categories, suppliers)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    history_clause = "s.sale_date > date((SELECT MAX(sale_date) FROM daily_sales), ?)"
    history = _query(
        f"""
        SELECT s.sale_date AS date, SUM(s.units_sold) AS units
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where + (' AND ' if where else 'WHERE ') + history_clause}
        GROUP BY s.sale_date ORDER BY s.sale_date
        """,
        params + [f"-{int(days)} days"],
    )
    forecast = _query(
        f"""
        SELECT f.forecast_date AS date, SUM(f.forecast_units) AS units
        FROM demand_forecasts f JOIN products p ON p.product_id = f.product_id
        {where}
        GROUP BY f.forecast_date ORDER BY f.forecast_date
        """,
        params,
    )
    return history, forecast


def get_backtest_tables():
    """Honest backtest results saved in Phase 10 (None if the files are missing)."""
    horizon = pd.read_csv(HORIZON_PATH) if HORIZON_PATH.exists() else None
    window = pd.read_csv(WINDOW_PATH) if WINDOW_PATH.exists() else None
    return horizon, window
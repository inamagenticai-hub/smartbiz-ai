"""
SmartBiz AI - Analytics service layer.

The dashboard calls these functions instead of writing SQL itself.
All numbers come from the SQLite database (data/smartbiz.db).

Common filters (all optional):
    start_date, end_date : "YYYY-MM-DD" strings
    categories           : list of category names
    suppliers            : list of supplier names
"""

import pandas as pd

from src.database.db_manager import DB_PATH, get_connection

VALID_METHODS = ("recent_avg", "ml")
URGENT_STATUSES = ("Stockout", "Critical", "Reorder now")
PRICE_WINDOW_DAYS = 28


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def database_ready():
    """True if the database file exists and has sales data."""
    if not DB_PATH.exists():
        return False
    try:
        with get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM daily_sales").fetchone()[0]
        return count > 0
    except Exception:
        return False


def _query(sql, params=()):
    with get_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def _placeholders(values):
    return ",".join("?" for _ in values)


def _product_filter(categories, suppliers, alias="p"):
    """SQL fragment and parameters for category and supplier filters."""
    clauses, params = [], []
    if categories:
        clauses.append(f"{alias}.category IN ({_placeholders(categories)})")
        params += list(categories)
    if suppliers:
        clauses.append(f"{alias}.supplier IN ({_placeholders(suppliers)})")
        params += list(suppliers)
    return clauses, params


def _sales_where(start_date, end_date, categories, suppliers):
    """WHERE clause for queries on daily_sales (alias s) joined with products (alias p)."""
    clauses, params = _product_filter(categories, suppliers)
    if start_date:
        clauses.append("s.sale_date >= ?")
        params.append(str(start_date))
    if end_date:
        clauses.append("s.sale_date <= ?")
        params.append(str(end_date))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def _check_method(method):
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got '{method}'.")


# ----------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------
def get_filter_options():
    """Values for the dashboard filters."""
    products = _query("SELECT category, supplier FROM products")
    dates = _query("SELECT MIN(sale_date) AS first, MAX(sale_date) AS last FROM daily_sales")
    return {
        "categories": sorted(products["category"].unique().tolist()),
        "suppliers": sorted(products["supplier"].unique().tolist()),
        "first_date": dates.loc[0, "first"],
        "last_date": dates.loc[0, "last"],
    }


# ----------------------------------------------------------------------
# Sales analysis
# ----------------------------------------------------------------------
def get_kpis(start_date=None, end_date=None, categories=None, suppliers=None):
    """Headline numbers for the selected period and products."""
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    df = _query(
        f"""
        SELECT COUNT(*) AS product_days,
               COALESCE(SUM(s.revenue), 0) AS revenue,
               COALESCE(SUM(s.units_sold), 0) AS units,
               COALESCE(SUM(s.revenue - s.units_sold * p.unit_cost), 0) AS gross_margin,
               COALESCE(AVG(CASE WHEN s.available_stock = 0 THEN 1.0 ELSE 0.0 END), 0) * 100
                   AS stockout_day_pct,
               COUNT(DISTINCT s.product_id) AS products
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        """,
        params,
    ).iloc[0]

    revenue = float(df["revenue"])
    return {
        "revenue": revenue,
        "units": int(df["units"]),
        "gross_margin": float(df["gross_margin"]),
        "gross_margin_pct": float(df["gross_margin"]) / revenue * 100 if revenue else 0.0,
        "stockout_day_pct": float(df["stockout_day_pct"]),
        "products": int(df["products"]),
        "product_days": int(df["product_days"]),
    }


def get_monthly_revenue(start_date=None, end_date=None, categories=None, suppliers=None):
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    return _query(
        f"""
        SELECT substr(s.sale_date, 1, 7) AS month,
               SUM(s.revenue) AS revenue,
               SUM(s.units_sold) AS units
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        GROUP BY month ORDER BY month
        """,
        params,
    )


def get_category_summary(start_date=None, end_date=None, categories=None, suppliers=None):
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    return _query(
        f"""
        SELECT p.category AS category,
               SUM(s.revenue) AS revenue,
               SUM(s.units_sold) AS units,
               AVG(CASE WHEN s.available_stock = 0 THEN 1.0 ELSE 0.0 END) * 100
                   AS stockout_day_pct
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        GROUP BY p.category ORDER BY revenue DESC
        """,
        params,
    )


def get_product_performance(start_date=None, end_date=None, categories=None, suppliers=None):
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    df = _query(
        f"""
        SELECT p.product_id AS product_id,
               p.product_name AS product_name,
               p.category AS category,
               SUM(s.revenue) AS revenue,
               SUM(s.units_sold) AS units,
               SUM(s.revenue - s.units_sold * p.unit_cost) AS gross_margin,
               AVG(CASE WHEN s.available_stock = 0 THEN 1.0 ELSE 0.0 END) * 100
                   AS stockout_day_pct,
               AVG(CASE WHEN s.promotion = 1 THEN 1.0 ELSE 0.0 END) * 100
                   AS promotion_day_pct
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        GROUP BY p.product_id, p.product_name, p.category
        ORDER BY revenue DESC
        """,
        params,
    )
    df["margin_pct"] = (df["gross_margin"] / df["revenue"].where(df["revenue"] > 0) * 100).fillna(0)
    return df


def get_weekday_pattern(start_date=None, end_date=None, categories=None, suppliers=None):
    """Average units per product per day, for each weekday (0 = Monday)."""
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    df = _query(
        f"""
        SELECT s.sale_date AS sale_date, s.units_sold AS units_sold
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        """,
        params,
    )
    if df.empty:
        return pd.DataFrame(columns=["weekday", "avg_units"])
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df["weekday"] = df["sale_date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    out = df.groupby("weekday")["units_sold"].mean().reindex(order).dropna()
    return out.rename("avg_units").reset_index()


# ----------------------------------------------------------------------
# Inventory
# ----------------------------------------------------------------------
def get_inventory_plan(method="recent_avg", categories=None, suppliers=None):
    """Inventory recommendations (one row per product) for a demand method."""
    _check_method(method)
    clauses, params = _product_filter(categories, suppliers)
    clauses.insert(0, "r.demand_method = ?")
    params.insert(0, method)
    return _query(
        f"""
        SELECT p.product_id AS product_id, p.product_name AS product_name,
               p.category AS category, p.supplier AS supplier,
               p.lead_time_days AS lead_time_days, p.unit_cost AS unit_cost,
               r.as_of_date, r.current_stock, r.current_reorder_level,
               r.avg_daily_demand, r.demand_std, r.lead_time_demand,
               r.safety_stock, r.reorder_point, r.target_stock_level,
               r.days_of_cover, r.status, r.recommended_order_qty,
               r.stock_value, r.order_cost, r.inventory_turnover_annual
        FROM inventory_recommendations r JOIN products p ON p.product_id = r.product_id
        WHERE {" AND ".join(clauses)}
        ORDER BY r.days_of_cover ASC
        """,
        params,
    )


def get_status_summary(method="recent_avg", categories=None, suppliers=None):
    """Number of products per status, plus order cost and stock value."""
    plan = get_inventory_plan(method, categories, suppliers)
    counts = plan["status"].value_counts().to_dict()
    urgent = plan[plan["status"].isin(URGENT_STATUSES)]
    return {
        "total_products": len(plan),
        "counts": {s: int(counts.get(s, 0))
                   for s in ["Stockout", "Critical", "Reorder now", "OK", "Overstock"]},
        "urgent_products": len(urgent),
        "order_cost": float(plan["order_cost"].sum()),
        "stock_value": float(plan["stock_value"].sum()),
        "as_of_date": plan["as_of_date"].iloc[0] if len(plan) else None,
    }


# ----------------------------------------------------------------------
# Forecasts
# ----------------------------------------------------------------------
def get_forecast(categories=None, suppliers=None):
    """Daily ML forecast per product for the next 30 days."""
    clauses, params = _product_filter(categories, suppliers)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return _query(
        f"""
        SELECT f.forecast_date AS forecast_date, f.product_id AS product_id,
               p.product_name AS product_name, p.category AS category,
               f.forecast_units AS forecast_units
        FROM demand_forecasts f JOIN products p ON p.product_id = f.product_id
        {where}
        ORDER BY f.forecast_date, p.product_id
        """,
        params,
    )


def _recent_median_price():
    """Median unit price of the last 28 days for each product."""
    df = _query(
        """
        SELECT product_id, unit_price FROM daily_sales
        WHERE sale_date > date((SELECT MAX(sale_date) FROM daily_sales), ?)
        """,
        (f"-{PRICE_WINDOW_DAYS} days",),
    )
    return df.groupby("product_id")["unit_price"].median()


def get_revenue_forecast(categories=None, suppliers=None):
    """ESTIMATED daily revenue = forecast units x recent median price."""
    forecast = get_forecast(categories, suppliers)
    if forecast.empty:
        return forecast.assign(price=[], forecast_revenue=[])
    forecast["price"] = forecast["product_id"].map(_recent_median_price())
    forecast["forecast_revenue"] = forecast["forecast_units"] * forecast["price"]
    return forecast


def get_forecast_vs_recent(categories=None, suppliers=None):
    """Per product: next 30 days forecast vs the last 30 days of real sales."""
    forecast = get_forecast(categories, suppliers)
    if forecast.empty:
        return pd.DataFrame()
    next_30 = forecast.groupby(["product_id", "product_name", "category"])[
        "forecast_units"].sum().rename("next_30d_forecast").reset_index()

    last_30 = _query(
        """
        SELECT product_id, SUM(units_sold) AS last_30d_actual
        FROM daily_sales
        WHERE sale_date > date((SELECT MAX(sale_date) FROM daily_sales), '-30 days')
        GROUP BY product_id
        """
    )
    out = next_30.merge(last_30, on="product_id", how="left")
    out["change_pct"] = (
        (out["next_30d_forecast"] / out["last_30d_actual"].where(out["last_30d_actual"] > 0) - 1)
        * 100
    ).fillna(0)
    return out.sort_values("next_30d_forecast", ascending=False).reset_index(drop=True)
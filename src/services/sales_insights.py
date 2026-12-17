"""
SmartBiz AI - Extra sales queries used by the Sales Analysis page.

Uses the same filters as analytics_service
(start_date, end_date, categories, suppliers).
"""

import pandas as pd

from src.services.analytics_service import _query, _sales_where


def get_category_monthly(start_date=None, end_date=None, categories=None, suppliers=None):
    """Revenue for every month and category."""
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    return _query(
        f"""
        SELECT substr(s.sale_date, 1, 7) AS month,
               p.category AS category,
               SUM(s.revenue) AS revenue,
               SUM(s.units_sold) AS units
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        GROUP BY month, p.category
        ORDER BY month, p.category
        """,
        params,
    )


def get_promotion_effect(start_date=None, end_date=None, categories=None, suppliers=None):
    """
    Observed average units per product-day on promotion days versus normal days.
    Stockouts reduce observed sales, so the true effect can be larger.
    """
    where, params = _sales_where(start_date, end_date, categories, suppliers)
    df = _query(
        f"""
        SELECT p.category AS category,
               s.promotion AS promotion,
               AVG(s.units_sold) AS avg_units,
               COUNT(*) AS product_days
        FROM daily_sales s JOIN products p ON p.product_id = s.product_id
        {where}
        GROUP BY p.category, s.promotion
        """,
        params,
    )
    if df.empty:
        return pd.DataFrame()

    avg = df.pivot(index="category", columns="promotion", values="avg_units")
    days = df.pivot(index="category", columns="promotion", values="product_days")
    if 0 not in avg.columns or 1 not in avg.columns:
        return pd.DataFrame()   # selected period has no promotion days (or only promotion days)

    out = pd.DataFrame({
        "normal_avg_units": avg[0],
        "promo_avg_units": avg[1],
        "promo_days": days[1],
    })
    out["uplift_pct"] = (out["promo_avg_units"] / out["normal_avg_units"] - 1) * 100
    return out.reset_index()
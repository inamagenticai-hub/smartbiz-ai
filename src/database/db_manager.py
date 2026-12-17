"""
SmartBiz AI - SQLite database manager.

Uses only standard SQL types, foreign keys and indexes, so the same schema
can later be moved to PostgreSQL with very small changes.

Tables:
    products, daily_sales, demand_forecasts, inventory_recommendations
"""

import sqlite3
from contextlib import contextmanager

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "smartbiz.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    product_id      TEXT PRIMARY KEY,
    product_name    TEXT NOT NULL,
    category        TEXT NOT NULL,
    supplier        TEXT NOT NULL,
    lead_time_days  INTEGER NOT NULL,
    unit_cost       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_sales (
    sale_date        TEXT NOT NULL,
    product_id       TEXT NOT NULL,
    units_sold       INTEGER NOT NULL,
    unit_price       REAL NOT NULL,
    revenue          REAL NOT NULL,
    available_stock  INTEGER NOT NULL,
    promotion        INTEGER NOT NULL,
    PRIMARY KEY (sale_date, product_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);

CREATE TABLE IF NOT EXISTS demand_forecasts (
    forecast_date   TEXT NOT NULL,
    product_id      TEXT NOT NULL,
    forecast_units  REAL NOT NULL,
    PRIMARY KEY (forecast_date, product_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);

CREATE TABLE IF NOT EXISTS inventory_recommendations (
    product_id               TEXT NOT NULL,
    demand_method            TEXT NOT NULL,
    as_of_date               TEXT NOT NULL,
    current_stock            INTEGER NOT NULL,
    current_reorder_level    INTEGER NOT NULL,
    avg_daily_demand         REAL NOT NULL,
    demand_std               REAL NOT NULL,
    lead_time_demand         REAL NOT NULL,
    safety_stock             REAL NOT NULL,
    reorder_point            REAL NOT NULL,
    target_stock_level       REAL NOT NULL,
    days_of_cover            REAL NOT NULL,
    status                   TEXT NOT NULL,
    recommended_order_qty    INTEGER NOT NULL,
    stock_value              REAL NOT NULL,
    order_cost               REAL NOT NULL,
    inventory_turnover_annual REAL NOT NULL,
    PRIMARY KEY (product_id, demand_method),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);

CREATE INDEX IF NOT EXISTS idx_sales_product ON daily_sales (product_id);
CREATE INDEX IF NOT EXISTS idx_sales_date ON daily_sales (sale_date);
"""

TABLES = ["products", "daily_sales", "demand_forecasts", "inventory_recommendations"]


@contextmanager
def get_connection(db_path=DB_PATH):
    """Open a connection with foreign keys on; commit on success, rollback on error."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_schema(conn):
    """Drop old tables and create fresh empty ones."""
    for table in reversed(TABLES):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.executescript(SCHEMA)


def read_table(table, conn=None):
    """Read a whole table into a dataframe."""
    if table not in TABLES:
        raise ValueError(f"Unknown table '{table}'. Valid tables: {TABLES}")
    if conn is not None:
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)
    with get_connection() as new_conn:
        return pd.read_sql_query(f"SELECT * FROM {table}", new_conn)


def run_query(sql, params=()):
    """Run a SELECT query and return a dataframe."""
    with get_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)
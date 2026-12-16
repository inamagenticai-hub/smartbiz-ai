"""
SmartBiz AI - Data loader and dataset inspection.

load_raw_data() is reused by later phases (cleaning, features, models).
Run this file directly to print an inspection report:
    python src\\data_processing\\data_loader.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "smartbiz_inventory_sales_raw.csv"

EXPECTED_COLUMNS = [
    "Date", "Product_ID", "Product_Name", "Category", "Units_Sold",
    "Unit_Price", "Revenue", "Available_Stock", "Supplier",
    "Lead_Time_Days", "Reorder_Level", "Inventory_Cost", "Promotion",
]


def load_raw_data(path=RAW_DATA_PATH):
    """Load the raw CSV and check that all expected columns exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run: python src\\data_processing\\generate_dataset.py"
        )

    df = pd.read_csv(path, parse_dates=["Date"])

    missing_columns = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return df


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def inspect_dataset(df):
    """Print a simple inspection report about the dataset."""
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    print_section("1. SHAPE (rows, columns)")
    print(df.shape)

    print_section("2. COLUMN DATA TYPES")
    print(df.dtypes.to_string())

    print_section("3. FIRST 5 ROWS")
    print(df.head())

    print_section("4. MISSING VALUES (count and percent)")
    missing = df.isna().sum()
    report = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": (missing / len(df) * 100).round(2),
    })
    print(report.to_string())

    print_section("5. DUPLICATE ROWS")
    print(f"Exact duplicate rows: {int(df.duplicated().sum())}")

    print_section("6. CATEGORY VALUES (check spelling problems)")
    print(df["Category"].value_counts(dropna=False).to_string())

    print_section("7. NUMERIC SUMMARY")
    numeric_cols = ["Units_Sold", "Unit_Price", "Revenue", "Available_Stock",
                    "Lead_Time_Days", "Reorder_Level", "Inventory_Cost"]
    print(df[numeric_cols].describe().round(2).to_string())

    print_section("8. BASIC SANITY CHECKS")
    print(f"Negative Units_Sold      : {int((df['Units_Sold'] < 0).sum())}")
    print(f"Negative Available_Stock : {int((df['Available_Stock'] < 0).sum())}")
    print(f"Unique products          : {df['Product_ID'].nunique()}")
    print(f"Unique suppliers         : {df['Supplier'].nunique()}")
    print(f"Date range               : {df['Date'].min().date()} to {df['Date'].max().date()}")

    print_section("9. AVERAGE UNITS SOLD PER DAY BY CATEGORY")
    clean_category = df["Category"].str.strip().str.title()
    print(df.groupby(clean_category)["Units_Sold"].mean().round(2).to_string())


if __name__ == "__main__":
    data = load_raw_data()
    inspect_dataset(data)
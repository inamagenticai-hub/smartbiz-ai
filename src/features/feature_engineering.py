"""
SmartBiz AI - Feature engineering for demand forecasting.

Target: Units_Sold (units sold on a given day for a given product).

LEAKAGE RULES (very important):
  * Lag and rolling features use only data from previous days (shift(1) first).
  * Revenue is never used (Revenue = Units_Sold x Unit_Price).
  * Same-day Available_Stock is never used (it is the stock AFTER today's sales).
  * Unit_Price and Promotion of the same day are allowed because a business
    plans prices and promotions in advance.

Run from the project root:
    python -m src.features.feature_engineering
"""

import numpy as np
import pandas as pd

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.data_processing.data_loader import PROJECT_ROOT

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "smartbiz_features.csv"

TARGET_COLUMN = "Units_Sold"
ID_COLUMNS = ["Date", "Product_ID", "Product_Name", "Category"]

FEATURE_COLUMNS = [
    # Calendar
    "DayOfWeek", "Month", "DayOfMonth", "WeekOfYear", "IsWeekend",
    # Lags of past sales
    "Units_Lag_1", "Units_Lag_7", "Units_Lag_14", "Units_Lag_28",
    # Rolling statistics of past sales
    "Units_Roll_Mean_7", "Units_Roll_Mean_14", "Units_Roll_Mean_28",
    "Units_Roll_Std_7", "Units_Roll_Std_28",
    # Price and promotion
    "Unit_Price", "Price_Ratio", "Promotion",
    # Stock history (only previous days)
    "Stockout_Lag_1", "Stockout_Count_7", "Stock_Cover_Days_Lag_1",
    # Product information
    "Lead_Time_Days", "Reorder_Level", "Inventory_Cost", "Category_Code", "Product_Code",
]

FORBIDDEN_FEATURES = ["Units_Sold", "Revenue", "Available_Stock"]
WARMUP_DAYS = 28


def by_product(df, column):
    """Group a column by product so that calculations never mix products."""
    return df.groupby("Product_ID")[column]


def build_features(clean_df):
    """Create all features. Returns a dataframe ready for model training."""
    df = clean_df.sort_values(["Product_ID", "Date"]).reset_index(drop=True)

    # Calendar features
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["DayOfMonth"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # Lag features: sales N days ago
    for lag in [1, 7, 14, 28]:
        df[f"Units_Lag_{lag}"] = by_product(df, "Units_Sold").shift(lag)

    # Rolling features: shift(1) first so today's sales are never included
    for window in [7, 14, 28]:
        df[f"Units_Roll_Mean_{window}"] = by_product(df, "Units_Sold").transform(
            lambda s, w=window: s.shift(1).rolling(w).mean()
        )
    for window in [7, 28]:
        df[f"Units_Roll_Std_{window}"] = by_product(df, "Units_Sold").transform(
            lambda s, w=window: s.shift(1).rolling(w).std()
        )

    # Price features: today's price compared with the recent average price
    df["Price_Roll_Mean_28"] = by_product(df, "Unit_Price").transform(
        lambda s: s.shift(1).rolling(28).mean()
    )
    df["Price_Ratio"] = df["Unit_Price"] / df["Price_Roll_Mean_28"]

    # Stock history features (previous days only)
    df["Stockout_Flag"] = (df["Available_Stock"] == 0).astype(int)
    df["Stockout_Lag_1"] = by_product(df, "Stockout_Flag").shift(1)
    df["Stockout_Count_7"] = by_product(df, "Stockout_Flag").transform(
        lambda s: s.shift(1).rolling(7).sum()
    )
    df["Stock_Lag_1"] = by_product(df, "Available_Stock").shift(1)
    df["Stock_Cover_Days_Lag_1"] = df["Stock_Lag_1"] / df["Units_Roll_Mean_7"].clip(lower=1)

    # Product information encoded as numbers
    df["Category_Code"] = df["Category"].astype("category").cat.codes
    df["Product_Code"] = df["Product_ID"].str[1:].astype(int)

    # The first 28 days of each product do not have enough history
    rows_before = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    print(f"Rows before: {rows_before} | rows removed (warm-up days): {rows_before - len(df)}")

    return df[ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]]


def validate_features(df):
    """Check for missing values, infinite values and data leakage."""
    problems = []

    if df[FEATURE_COLUMNS].isna().any().any():
        problems.append("Missing values found in features.")
    if np.isinf(df[FEATURE_COLUMNS].to_numpy(dtype=float)).any():
        problems.append("Infinite values found in features.")

    leaked = [c for c in FORBIDDEN_FEATURES if c in FEATURE_COLUMNS]
    if leaked:
        problems.append(f"Leakage: forbidden columns used as features: {leaked}")

    # Units_Lag_1 must equal the previous day's Units_Sold for the same product
    previous_day = df.groupby("Product_ID")["Units_Sold"].shift(1)
    has_previous = previous_day.notna()
    if not (previous_day[has_previous] == df.loc[has_previous, "Units_Lag_1"]).all():
        problems.append("Units_Lag_1 does not match the previous day's sales.")

    if problems:
        raise ValueError("Feature validation failed: " + " | ".join(problems))


def main():
    clean_df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Date"])
    features_df = build_features(clean_df)
    validate_features(features_df)

    features_df.to_csv(FEATURES_PATH, index=False)

    print("-" * 60)
    print(f"Feature table shape : {features_df.shape}")
    print(f"Number of features  : {len(FEATURE_COLUMNS)}")
    print(f"Target column       : {TARGET_COLUMN}")
    print(f"Date range          : {features_df['Date'].min().date()} to {features_df['Date'].max().date()}")
    print("Validation passed: no missing values, no infinite values, no leakage in lag features.")
    print(f"Saved: {FEATURES_PATH}")


if __name__ == "__main__":
    main()
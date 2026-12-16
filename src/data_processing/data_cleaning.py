"""
SmartBiz AI - Data cleaning.

Reads the raw synthetic dataset, fixes known data quality problems,
validates the result and saves it to data/processed/smartbiz_clean.csv.

Run from the project root:
    python -m src.data_processing.data_cleaning
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT, load_raw_data

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_DATA_PATH = PROCESSED_DIR / "smartbiz_clean.csv"

VALID_CATEGORIES = {"Grocery", "Beverages", "Pharmacy", "Household", "Personal Care"}


def clean_data(raw_df):
    """Clean the raw dataframe. Returns (clean_df, report_dict)."""
    df = raw_df.copy()
    report = {"rows_before": len(df)}

    # 1. Clean text columns (extra spaces, inconsistent capital letters)
    for col in ["Product_ID", "Product_Name", "Category", "Supplier"]:
        df[col] = df[col].str.strip()
    df["Category"] = df["Category"].str.title()

    # 2. Remove exact duplicate rows
    rows_before_dedup = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = rows_before_dedup - len(df)

    # 3. Sort so that "previous day" and "next day" are correct for each product
    df = df.sort_values(["Product_ID", "Date"]).reset_index(drop=True)

    # 4. Missing Supplier: one product always has one supplier
    report["supplier_missing"] = int(df["Supplier"].isna().sum())
    df["Supplier"] = df.groupby("Product_ID")["Supplier"].transform("first")

    # 5. Missing Unit_Price
    missing_price = df["Unit_Price"].isna()
    report["price_missing"] = int(missing_price.sum())

    # 5a. Recover from Revenue / Units_Sold where units were sold
    can_recover = missing_price & (df["Units_Sold"] > 0)
    df.loc[can_recover, "Unit_Price"] = (
        df.loc[can_recover, "Revenue"] / df.loc[can_recover, "Units_Sold"]
    ).round(2)
    report["price_recovered_from_revenue"] = int(can_recover.sum())

    # 5b. Rows with zero sales cannot be recovered: use the nearest known price
    still_missing = df["Unit_Price"].isna()
    df["Unit_Price"] = df.groupby("Product_ID")["Unit_Price"].transform(
        lambda s: s.ffill().bfill()
    )
    report["price_filled_from_nearby_day"] = int(still_missing.sum())

    # 6. Missing Available_Stock: estimate between previous and next day
    report["stock_missing"] = int(df["Available_Stock"].isna().sum())
    df["Available_Stock"] = df.groupby("Product_ID")["Available_Stock"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    df["Available_Stock"] = df["Available_Stock"].round().astype(int)

    report["rows_after"] = len(df)
    return df, report


def validate_clean_data(df):
    """Stop with a clear error if the cleaned data is still not usable."""
    problems = []

    if df.isna().any().any():
        problems.append("Missing values still exist.")
    if df.duplicated().any():
        problems.append("Exact duplicate rows still exist.")
    if df.duplicated(["Date", "Product_ID"]).any():
        problems.append("More than one row exists for the same product on the same date.")
    if set(df["Category"].unique()) != VALID_CATEGORIES:
        problems.append(f"Unexpected categories: {sorted(df['Category'].unique())}")

    expected_rows = df["Product_ID"].nunique() * df["Date"].nunique()
    if len(df) != expected_rows:
        problems.append(f"Expected {expected_rows} rows (products x days) but found {len(df)}.")

    for col in ["Units_Sold", "Unit_Price", "Revenue", "Available_Stock"]:
        if (df[col] < 0).any():
            problems.append(f"Negative values found in {col}.")

    if problems:
        raise ValueError("Validation failed: " + " | ".join(problems))


def main():
    raw_df = load_raw_data()
    clean_df, report = clean_data(raw_df)
    validate_clean_data(clean_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)

    print("CLEANING REPORT")
    print("-" * 50)
    for key, value in report.items():
        print(f"{key:35s}: {value}")
    print("-" * 50)
    print("Validation passed: no missing values, no duplicates, complete daily records.")
    print(f"Saved clean file: {CLEAN_DATA_PATH}")


if __name__ == "__main__":
    main()
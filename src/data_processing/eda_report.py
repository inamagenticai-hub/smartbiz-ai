"""
SmartBiz AI - Exploratory Data Analysis (EDA).

Reads the cleaned dataset, saves 7 charts to reports/figures and prints
key findings.

Run from the project root:
    python -m src.data_processing.eda_report
"""

import matplotlib

matplotlib.use("Agg")  # save charts to files, do not open windows

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.data_processing.data_loader import PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

sns.set_theme(style="whitegrid")


def load_clean_data():
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at {CLEAN_DATA_PATH}. "
            "Run: python -m src.data_processing.data_cleaning"
        )
    return pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Date"])


def save_figure(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {filename}")


def chart_monthly_revenue(df):
    monthly = df.groupby(df["Date"].dt.to_period("M"))["Revenue"].sum().to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly.index, monthly.values, marker="o", color="#2563eb")
    ax.set_title("Total Monthly Revenue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    save_figure(fig, "01_monthly_revenue.png")


def chart_category_seasonality(df):
    month = df["Date"].dt.to_period("M").dt.to_timestamp()
    avg_units = df.groupby([month, df["Category"]])["Units_Sold"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 5))
    avg_units.plot(ax=ax, marker="o")
    ax.set_title("Average Daily Units Sold per Product, by Category and Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average units per product per day")
    ax.legend(title="Category")
    save_figure(fig, "02_category_seasonality.png")


def chart_weekday_pattern(df):
    weekday_avg = (
        df.groupby(df["Date"].dt.day_name())["Units_Sold"].mean().reindex(WEEKDAY_ORDER)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=weekday_avg.index, y=weekday_avg.values, color="#10b981", ax=ax)
    ax.set_title("Average Units Sold by Day of Week")
    ax.set_xlabel("Day of week")
    ax.set_ylabel("Average units per product per day")
    save_figure(fig, "03_weekday_pattern.png")


def chart_top_products(df):
    top = df.groupby("Product_Name")["Revenue"].sum().nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#f59e0b")
    ax.set_title("Top 10 Products by Total Revenue")
    ax.set_xlabel("Total revenue")
    save_figure(fig, "04_top_products_revenue.png")


def chart_stockout_risk(df):
    stockout_pct = (
        (df["Available_Stock"] == 0).groupby(df["Product_Name"]).mean() * 100
    ).nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(stockout_pct.index, stockout_pct.values, color="#ef4444")
    ax.set_title("Top 10 Products by Stockout Days (% of days with zero stock)")
    ax.set_xlabel("Percent of days out of stock")
    save_figure(fig, "05_stockout_risk.png")


def chart_days_of_cover(df):
    grouped = df.groupby("Product_Name")
    cover = (grouped["Available_Stock"].mean() / grouped["Units_Sold"].mean()).nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(cover.index, cover.values, color="#8b5cf6")
    ax.set_title("Top 10 Products by Average Days of Stock Cover (overstock candidates)")
    ax.set_xlabel("Average stock / average daily units sold (days)")
    save_figure(fig, "06_days_of_cover.png")


def chart_correlation(df):
    cols = ["Units_Sold", "Unit_Price", "Revenue", "Available_Stock",
            "Lead_Time_Days", "Reorder_Level", "Inventory_Cost", "Promotion"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Correlation Between Numeric Columns")
    save_figure(fig, "07_correlation_heatmap.png")


def print_findings(df):
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    print(f"Total revenue (2 years): {df['Revenue'].sum():,.0f}")

    monthly = df.groupby(df["Date"].dt.to_period("M"))["Revenue"].sum()
    print(f"Best month : {monthly.idxmax()} ({monthly.max():,.0f})")
    print(f"Worst month: {monthly.idxmin()} ({monthly.min():,.0f})")

    print("\nRevenue by category:")
    print(df.groupby("Category")["Revenue"].sum().sort_values(ascending=False).round(0).to_string())

    weekday_avg = df.groupby(df["Date"].dt.day_name())["Units_Sold"].mean()
    print(f"\nBusiest weekday : {weekday_avg.idxmax()} ({weekday_avg.max():.1f} units)")
    print(f"Quietest weekday: {weekday_avg.idxmin()} ({weekday_avg.min():.1f} units)")

    promo = df.groupby(["Category", "Promotion"])["Units_Sold"].mean().unstack()
    uplift = ((promo[1] / promo[0] - 1) * 100).round(1)
    print("\nAverage unit-sales change on promotion days (observed, % vs normal days):")
    print(uplift.to_string())

    overall_stockout = (df["Available_Stock"] == 0).mean() * 100
    stockout_pct = (df["Available_Stock"] == 0).groupby(df["Product_Name"]).mean() * 100
    print(f"\nStockout days overall: {overall_stockout:.2f}% of product-days")
    print(f"Products with more than 5% stockout days: {int((stockout_pct > 5).sum())} of {len(stockout_pct)}")
    print("Highest stockout products:")
    print(stockout_pct.nlargest(5).round(1).to_string())


def main():
    df = load_clean_data()
    print(f"Loaded clean data: {df.shape[0]} rows, {df.shape[1]} columns\n")

    chart_monthly_revenue(df)
    chart_category_seasonality(df)
    chart_weekday_pattern(df)
    chart_top_products(df)
    chart_stockout_risk(df)
    chart_days_of_cover(df)
    chart_correlation(df)

    print_findings(df)
    print(f"\nAll charts are in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
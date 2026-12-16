"""
SmartBiz AI - Diagnostics for the multi-day backtest.

Why did the ML forecast lose to the 28-day average on window totals?
This script re-runs the backtest once, saves the detailed results and
breaks the error down by stockout days, promotion days and category.

The blend weight is FIXED at 50/50 (not tuned), because the backtest
origins lie in the test period and tuning on them would leak test information.

Run from the project root:
    python -m src.forecasting.backtest_diagnostics
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.forecasting.backtest import FIRST_ORIGIN, HORIZON, ORIGIN_STEP, run_backtest
from src.forecasting.demand_forecaster import load_history, load_model
from src.models.evaluation import wape

MERGED_PATH = PROJECT_ROOT / "reports" / "backtest_merged.csv"
DIAGNOSTICS_PATH = PROJECT_ROOT / "reports" / "backtest_diagnostics.csv"
BLEND_WEIGHT_ML = 0.5  # fixed on purpose, never tuned on the test period
METHODS = {
    "ML": "Forecast_Units",
    "Baseline": "Baseline_Units",
    "Blend": "Blend_Units",
}


def window_totals(merged, days):
    """Total forecast and total actual demand per product per origin."""
    part = merged[merged["Horizon_Day"] <= days]
    totals = (
        part.groupby(["Origin", "Product_ID", "Category"])
        .agg(
            Forecast_Units=("Forecast_Units", "sum"),
            Baseline_Units=("Baseline_Units", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Promo_Days=("Promotion", "sum"),
            Stockout_Days=("Stockout", "sum"),
        )
        .reset_index()
    )
    totals["Blend_Units"] = (
        BLEND_WEIGHT_ML * totals["Forecast_Units"]
        + (1 - BLEND_WEIGHT_ML) * totals["Baseline_Units"]
    )
    return totals


def score(totals):
    """WAPE and bias (in percent) for every method."""
    actual_total = totals["Units_Sold"].sum()
    row = {"Windows": len(totals)}
    for name, column in METHODS.items():
        row[f"{name}_WAPE_%"] = wape(totals["Units_Sold"], totals[column])
    for name, column in METHODS.items():
        row[f"{name}_Bias_%"] = (totals[column].sum() - actual_total) / actual_total * 100
    return row


def breakdown(totals, column, bins, labels):
    """Score separately for groups of windows (for example by stockout days)."""
    totals = totals.copy()
    totals["Group"] = pd.cut(totals[column], bins=bins, labels=labels)
    rows = []
    for group, part in totals.groupby("Group", observed=True):
        rows.append({"Group": group, **score(part)})
    return pd.DataFrame(rows).set_index("Group").round(2)


def main():
    history = load_history()
    model = load_model()

    last_origin = history["Date"].max() - pd.Timedelta(days=HORIZON)
    origins = list(pd.date_range(FIRST_ORIGIN, last_origin, freq=ORIGIN_STEP))
    print(f"Re-running backtest: {len(origins)} origins (this takes a few minutes)...\n")

    merged = run_backtest(history, model, origins)

    # Add what really happened on each day: promotion and stockout
    extra = history[["Date", "Product_ID", "Promotion", "Available_Stock"]].copy()
    extra["Stockout"] = (extra["Available_Stock"] == 0).astype(int)
    merged = merged.merge(extra[["Date", "Product_ID", "Promotion", "Stockout"]],
                          on=["Date", "Product_ID"], how="left")
    if merged[["Promotion", "Stockout"]].isna().any().any():
        raise ValueError("Missing promotion or stockout information after merge.")

    MERGED_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_PATH, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("\n1. OVERALL WINDOW TOTALS (lower WAPE is better; Blend = 50% ML + 50% Baseline)")
    overall = pd.DataFrame(
        {days: score(window_totals(merged, days)) for days in (7, 14, 30)}
    ).T.round(2)
    overall.index.name = "Window_Days"
    print(overall.to_string())

    totals_30 = window_totals(merged, 30)

    print("\n2. 30-DAY WINDOWS BY NUMBER OF STOCKOUT DAYS INSIDE THE WINDOW")
    by_stockout = breakdown(totals_30, "Stockout_Days", [-1, 0, 3, 30],
                            ["0 days", "1-3 days", "4+ days"])
    print(by_stockout.to_string())

    print("\n3. 30-DAY WINDOWS BY NUMBER OF PROMOTION DAYS INSIDE THE WINDOW")
    by_promo = breakdown(totals_30, "Promo_Days", [-1, 0, 5, 30],
                         ["0 days", "1-5 days", "6+ days"])
    print(by_promo.to_string())

    print("\n4. 30-DAY WINDOWS BY CATEGORY")
    rows = [{"Category": cat, **score(part)} for cat, part in totals_30.groupby("Category")]
    by_category = pd.DataFrame(rows).set_index("Category").round(2)
    print(by_category.to_string())

    combined = pd.concat(
        {"overall_30d": overall.loc[[30]].rename_axis("Group"),
         "by_stockout": by_stockout, "by_promo": by_promo, "by_category": by_category.rename_axis("Group")}
    )
    combined.to_csv(DIAGNOSTICS_PATH)

    print(f"\nSaved: {MERGED_PATH}")
    print(f"Saved: {DIAGNOSTICS_PATH}")


if __name__ == "__main__":
    main()
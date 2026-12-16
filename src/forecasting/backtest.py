"""
SmartBiz AI - Rolling-origin backtest of the multi-day demand forecaster.

For many past "origin" dates we pretend to know the data only up to that
date, forecast the next 30 days, and compare with what really happened.
Origins are all AFTER the model's training period (2025-06-30), so there
is no leakage.

Baseline for comparison: average daily sales of the last 28 days x number of days.

NOTE: actual sales contain promotions and stockouts, but the forecaster
assumes no promotions and no stockouts. This is part of the real-world error.

Run from the project root:
    python -m src.forecasting.backtest
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.forecasting.demand_forecaster import forecast_demand, load_history, load_model
from src.models.evaluation import wape

HORIZON = 30
FIRST_ORIGIN = pd.Timestamp("2025-07-01")
ORIGIN_STEP = "7D"
HORIZON_DAYS_TO_SHOW = [1, 2, 3, 5, 7, 10, 14, 21, 30]
WINDOWS = [7, 14, 30]

HORIZON_RESULTS_PATH = PROJECT_ROOT / "reports" / "backtest_by_horizon.csv"
WINDOW_RESULTS_PATH = PROJECT_ROOT / "reports" / "backtest_window_totals.csv"


def run_backtest(history, model, origins):
    """Forecast from every origin and attach the real sales."""
    frames = []
    for number, origin in enumerate(origins, start=1):
        past = history[history["Date"] <= origin]

        forecast = forecast_demand(past, model, HORIZON)
        forecast["Origin"] = origin
        forecast["Horizon_Day"] = (forecast["Date"] - origin).dt.days

        # Baseline: average daily sales of the last 28 days
        recent = past[past["Date"] > origin - pd.Timedelta(days=28)]
        baseline = recent.groupby("Product_ID")["Units_Sold"].mean()
        forecast["Baseline_Units"] = forecast["Product_ID"].map(baseline)

        frames.append(forecast)
        print(f"Origin {number}/{len(origins)} done: {origin.date()}", flush=True)

    all_forecasts = pd.concat(frames, ignore_index=True)
    actual = history[["Date", "Product_ID", "Units_Sold"]]
    merged = all_forecasts.merge(actual, on=["Date", "Product_ID"], how="left")

    if merged["Units_Sold"].isna().any():
        raise ValueError("Some forecast dates have no real sales to compare with.")
    return merged


def horizon_table(merged):
    """Accuracy for a single day at a given distance from the origin."""
    rows = []
    for day in HORIZON_DAYS_TO_SHOW:
        part = merged[merged["Horizon_Day"] == day]
        rows.append({
            "Horizon_Day": day,
            "Rows": len(part),
            "ML_WAPE_%": wape(part["Units_Sold"], part["Forecast_Units"]),
            "Baseline_WAPE_%": wape(part["Units_Sold"], part["Baseline_Units"]),
            "ML_Bias_units": (part["Forecast_Units"] - part["Units_Sold"]).mean(),
        })
    return pd.DataFrame(rows).set_index("Horizon_Day").round(2)


def window_table(merged):
    """Accuracy of TOTAL demand over the next 7 / 14 / 30 days per product."""
    rows = []
    for days in WINDOWS:
        part = merged[merged["Horizon_Day"] <= days]
        totals = part.groupby(["Origin", "Product_ID"])[
            ["Forecast_Units", "Baseline_Units", "Units_Sold"]
        ].sum()
        actual_total = totals["Units_Sold"].sum()
        rows.append({
            "Window_Days": days,
            "Windows": len(totals),
            "ML_WAPE_%": wape(totals["Units_Sold"], totals["Forecast_Units"]),
            "Baseline_WAPE_%": wape(totals["Units_Sold"], totals["Baseline_Units"]),
            "ML_Bias_%": (totals["Forecast_Units"].sum() - actual_total) / actual_total * 100,
            "Baseline_Bias_%": (totals["Baseline_Units"].sum() - actual_total) / actual_total * 100,
        })
    return pd.DataFrame(rows).set_index("Window_Days").round(2)


def main():
    history = load_history()
    model = load_model()

    last_date = history["Date"].max()
    last_origin = last_date - pd.Timedelta(days=HORIZON)
    origins = list(pd.date_range(FIRST_ORIGIN, last_origin, freq=ORIGIN_STEP))

    print(f"Backtest: {len(origins)} origins from {origins[0].date()} to {origins[-1].date()}, "
          f"{HORIZON}-day horizon each.\n")
    merged = run_backtest(history, model, origins)

    by_horizon = horizon_table(merged)
    by_window = window_table(merged)

    print("\nACCURACY BY DAYS AHEAD (single day, per product; lower WAPE is better)")
    print("-" * 75)
    print(by_horizon.to_string())

    print("\nACCURACY OF TOTAL DEMAND OVER A WINDOW (per product; this is what reordering uses)")
    print("-" * 75)
    print(by_window.to_string())
    print("-" * 75)
    print("Bias % > 0 means the forecast is higher than the real sales; < 0 means lower.")

    for days, row in by_window.iterrows():
        better = "ML forecast" if row["ML_WAPE_%"] < row["Baseline_WAPE_%"] else "28-day average baseline"
        print(f"{days:>2}-day window: more accurate = {better}")

    HORIZON_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    by_horizon.to_csv(HORIZON_RESULTS_PATH)
    by_window.to_csv(WINDOW_RESULTS_PATH)
    print(f"\nSaved: {HORIZON_RESULTS_PATH}")
    print(f"Saved: {WINDOW_RESULTS_PATH}")


if __name__ == "__main__":
    main()
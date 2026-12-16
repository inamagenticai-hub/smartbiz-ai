"""
SmartBiz AI - Multi-day demand forecaster (recursive forecasting).

The saved XGBoost model predicts ONE day at a time. To forecast several days
we predict day 1, treat that prediction as "past sales", then predict day 2,
and so on. The same build_features() code from training is reused, so the
forecast features are always identical to the training features.

Assumptions about the unknown future (documented limitations):
  * No promotions (Promotion = 0).
  * Price stays at the median price of the last 28 days.
  * No stockouts: stock stays at the recent median level, so the forecast
    shows demand WITHOUT stock limits (what we need for reordering).

Run from the project root:
    python -m src.forecasting.demand_forecaster
"""

import contextlib
import io

import joblib
import numpy as np
import pandas as pd

from src.data_processing.data_cleaning import CLEAN_DATA_PATH
from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS, build_features
from src.models.final_evaluation import MODEL_PATH

HISTORY_DAYS = 60   # recent days kept as input (features need at least 28)
STATIC_COLUMNS = ["Product_ID", "Product_Name", "Category", "Supplier",
                  "Lead_Time_Days", "Reorder_Level", "Inventory_Cost"]
FORECAST_PATH = PROJECT_ROOT / "reports" / "demand_forecast_next_30_days.csv"


def load_history():
    """Load the cleaned sales history."""
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at {CLEAN_DATA_PATH}. "
            "Run: python -m src.data_processing.data_cleaning"
        )
    return pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Date"])


def load_model():
    """Load the saved XGBoost model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. "
            "Run: python -m src.models.final_evaluation"
        )
    return joblib.load(MODEL_PATH)


def build_future_rows(window, next_date):
    """Create one row per product for the next day, using the assumptions above."""
    latest = window.sort_values("Date").groupby("Product_ID").tail(1)
    future = latest[STATIC_COLUMNS].copy()

    recent = window[window["Date"] > window["Date"].max() - pd.Timedelta(days=28)]
    price = recent.groupby("Product_ID")["Unit_Price"].median()
    stock = recent.groupby("Product_ID")["Available_Stock"].median().clip(lower=1)

    future["Date"] = next_date
    future["Units_Sold"] = np.nan          # filled with the prediction
    future["Unit_Price"] = future["Product_ID"].map(price)
    future["Revenue"] = np.nan
    future["Available_Stock"] = future["Product_ID"].map(stock)
    future["Promotion"] = 0
    return future


def forecast_demand(history, model, horizon):
    """Forecast daily units for every product for the next `horizon` days."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day.")

    history = history.sort_values(["Product_ID", "Date"])
    origin = history["Date"].max()
    window = history[history["Date"] > origin - pd.Timedelta(days=HISTORY_DAYS)].copy()
    n_products = window["Product_ID"].nunique()

    results = []
    for step in range(1, horizon + 1):
        next_date = origin + pd.Timedelta(days=step)
        future = build_future_rows(window, next_date)
        extended = pd.concat([window, future], ignore_index=True)

        # build_features prints a progress line; hide it inside this loop
        with contextlib.redirect_stdout(io.StringIO()):
            features = build_features(extended)

        today = features[features["Date"] == next_date]
        if len(today) != n_products:
            raise RuntimeError(
                f"Feature building failed for {next_date.date()}: "
                f"expected {n_products} products, got {len(today)}."
            )

        predictions = np.clip(model.predict(today[FEATURE_COLUMNS]), 0, None)
        by_product = pd.Series(predictions, index=today["Product_ID"].to_numpy())

        future["Units_Sold"] = future["Product_ID"].map(by_product)
        future["Revenue"] = future["Units_Sold"] * future["Unit_Price"]

        window = pd.concat([window, future], ignore_index=True)
        results.append(
            future[["Date", "Product_ID", "Product_Name", "Category", "Units_Sold"]]
            .rename(columns={"Units_Sold": "Forecast_Units"})
        )

    return pd.concat(results, ignore_index=True)


def validate_forecast(forecast, history, horizon):
    """Stop with a clear error if the forecast is not usable."""
    problems = []
    n_products = history["Product_ID"].nunique()

    if len(forecast) != n_products * horizon:
        problems.append(f"Expected {n_products * horizon} rows but found {len(forecast)}.")
    if forecast["Forecast_Units"].isna().any():
        problems.append("Forecast contains missing values.")
    if (forecast["Forecast_Units"] < 0).any():
        problems.append("Forecast contains negative values.")
    if forecast.duplicated(["Date", "Product_ID"]).any():
        problems.append("Duplicate product-date rows in forecast.")

    if problems:
        raise ValueError("Forecast validation failed: " + " | ".join(problems))


def main():
    horizon = 30
    history = load_history()
    model = load_model()
    origin = history["Date"].max()

    print(f"History ends on {origin.date()}. Forecasting the next {horizon} days "
          f"({(origin + pd.Timedelta(days=1)).date()} to {(origin + pd.Timedelta(days=horizon)).date()})...")
    forecast = forecast_demand(history, model, horizon)
    validate_forecast(forecast, history, horizon)

    FORECAST_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(FORECAST_PATH, index=False)

    days_ahead = (forecast["Date"] - origin).dt.days
    summary = pd.DataFrame({
        f"Next_{h}d": forecast[days_ahead <= h].groupby("Product_Name")["Forecast_Units"].sum()
        for h in (7, 14, 30)
    })
    last_30 = history[history["Date"] > origin - pd.Timedelta(days=30)]
    summary["Last_30d_Actual"] = last_30.groupby("Product_Name")["Units_Sold"].sum()

    print("\nFORECAST SUMMARY (units per product), first 10 products:")
    print(summary.round(0).astype(int).head(10).to_string())

    forecast_30 = summary["Next_30d"].sum()
    actual_30 = summary["Last_30d_Actual"].sum()
    print(f"\nAll products, next 30 days forecast : {forecast_30:,.0f} units")
    print(f"All products, last 30 days actual   : {actual_30:,.0f} units")
    print(f"Difference                          : {(forecast_30 / actual_30 - 1) * 100:+.1f}%")

    print("\nForecast by category (next 30 days vs last 30 days actual):")
    by_category = forecast.groupby("Category")["Forecast_Units"].sum().to_frame("Next_30d")
    by_category["Last_30d_Actual"] = last_30.groupby("Category")["Units_Sold"].sum()
    by_category["Change_%"] = ((by_category["Next_30d"] / by_category["Last_30d_Actual"] - 1) * 100).round(1)
    print(by_category.round(0).to_string())

    print("\nValidation passed: correct row count, no missing, no negative, no duplicates.")
    print(f"Saved: {FORECAST_PATH}")


if __name__ == "__main__":
    main()
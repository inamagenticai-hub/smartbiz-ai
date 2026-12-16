"""
SmartBiz AI - Simple baseline forecasts (no machine learning).

Baselines are the minimum standard. A machine learning model is only
useful if it beats them. They are evaluated on the VALIDATION set only;
the test set is kept untouched until the final evaluation.

Run from the project root:
    python -m src.models.baselines
"""

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import TARGET_COLUMN
from src.models.data_split import load_feature_data, split_by_time, validate_split
from src.models.evaluation import calculate_metrics

RESULTS_PATH = PROJECT_ROOT / "reports" / "baseline_validation_results.csv"

# Baseline name -> existing feature column used directly as the prediction
BASELINES = {
    "Naive: same as yesterday": "Units_Lag_1",
    "Seasonal naive: same weekday last week": "Units_Lag_7",
    "Average of last 7 days": "Units_Roll_Mean_7",
    "Average of last 28 days": "Units_Roll_Mean_28",
}


def evaluate_baselines(valid_df):
    """Score every baseline on the validation data."""
    rows = []
    for name, column in BASELINES.items():
        metrics = calculate_metrics(valid_df[TARGET_COLUMN], valid_df[column])
        rows.append({"Baseline": name, **metrics})
    return pd.DataFrame(rows).set_index("Baseline").round(3)


def main():
    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    zero_days = int((valid[TARGET_COLUMN] == 0).sum())
    print(f"Validation rows: {len(valid)} | rows with zero sales (excluded from MAPE): {zero_days}")
    print(f"Average daily units sold in validation: {valid[TARGET_COLUMN].mean():.2f}\n")

    results = evaluate_baselines(valid)
    print("BASELINE RESULTS ON VALIDATION SET")
    print("-" * 80)
    print(results.to_string())
    print("-" * 80)

    best = results["MAE"].idxmin()
    print(f"Best baseline by MAE: {best} (MAE = {results.loc[best, 'MAE']})")
    print("Any machine learning model must beat this number to be considered useful.")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH)
    print(f"Saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
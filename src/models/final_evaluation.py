"""
SmartBiz AI - Final model training, one-time TEST evaluation and model saving.

Selection rule (decided BEFORE looking at the test set):
    use the tuned XGBoost settings if they were better than the default
    settings on the validation set, otherwise use the default settings.

Training uses train + validation data. The test set is used only to measure
the final score. Do NOT change the model after seeing the test results.

NOTE: this is a ONE-DAY-AHEAD evaluation (the model sees real sales up to
the previous day). Multi-day forecasting is handled in Phase 10.

Run from the project root:
    python -m src.models.final_evaluation
"""

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.baselines import BASELINES
from src.models.data_split import get_xy, load_feature_data, split_by_time, validate_split
from src.models.evaluation import calculate_metrics
from src.models.model_comparison import RANDOM_SEED, get_models
from src.models.tune_xgboost import BEST_PARAMS_PATH

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_demand_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TEST_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_test_results.csv"
CATEGORY_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_test_results_by_category.csv"
MONTH_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_test_results_by_month.csv"


def build_final_model():
    """Create the final XGBoost model using the rule written at the top of this file."""
    if not BEST_PARAMS_PATH.exists():
        raise FileNotFoundError(
            f"Tuning results not found at {BEST_PARAMS_PATH}. "
            "Run: python -m src.models.tune_xgboost"
        )
    with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as file:
        tuning = json.load(file)

    if tuning["tuned_is_better"]:
        model = XGBRegressor(**tuning["best_params"], n_jobs=-1, random_state=RANDOM_SEED)
        return model, "tuned", tuning["best_params"]

    return get_models()["XGBoost"], "default", {}


def grouped_metrics(df, group_column):
    """Calculate metrics separately for each group (category or month)."""
    rows = []
    for name, part in df.groupby(group_column):
        rows.append({
            group_column: str(name),
            "Rows": len(part),
            **calculate_metrics(part[TARGET_COLUMN], part["Prediction"]),
        })
    return pd.DataFrame(rows).set_index(group_column).round(3)


def main():
    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    train_full = pd.concat([train, valid])
    X_train, y_train = get_xy(train_full)
    X_test, y_test = get_xy(test)

    model, model_kind, params = build_final_model()
    print(f"Training final {model_kind} XGBoost on {len(train_full)} rows "
          f"({train_full['Date'].min().date()} to {train_full['Date'].max().date()})...")
    model.fit(X_train, y_train)

    raw_predictions = model.predict(X_test)
    predictions = np.clip(raw_predictions, 0, None)
    model_metrics = calculate_metrics(y_test, predictions)

    # Baselines on the same test set
    rows = [{"Model": "XGBoost (final)", **model_metrics}]
    for name, column in BASELINES.items():
        rows.append({"Model": name, **calculate_metrics(y_test, test[column])})
    results = pd.DataFrame(rows).set_index("Model").round(3).sort_values("MAE")

    print(f"\nFINAL TEST RESULTS ({test['Date'].min().date()} to {test['Date'].max().date()}, "
          f"{len(test)} rows)")
    print("-" * 80)
    print(results.to_string())
    print("-" * 80)

    best_baseline_mae = results.drop(index="XGBoost (final)")["MAE"].min()
    change = (best_baseline_mae - model_metrics["MAE"]) / best_baseline_mae * 100
    if change > 0:
        print(f"On the test set the final model has {change:.1f}% lower MAE than the best baseline.")
    else:
        print(f"On the test set the final model is {abs(change):.1f}% WORSE than the best baseline.")

    # Breakdown by category and by month
    test_eval = test.copy()
    test_eval["Prediction"] = predictions
    test_eval["Month"] = test_eval["Date"].dt.to_period("M")

    by_category = grouped_metrics(test_eval, "Category")
    by_month = grouped_metrics(test_eval, "Month")

    print("\nTEST RESULTS BY CATEGORY")
    print(by_category.to_string())
    print("\nTEST RESULTS BY MONTH")
    print(by_month.to_string())

    # Save reports
    TEST_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(TEST_RESULTS_PATH)
    by_category.to_csv(CATEGORY_RESULTS_PATH)
    by_month.to_csv(MONTH_RESULTS_PATH)

    # Save model and metadata
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_type": "XGBRegressor",
        "settings_used": model_kind,
        "params": params,
        "target": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
        "trained_on": {
            "start": str(train_full["Date"].min().date()),
            "end": str(train_full["Date"].max().date()),
            "rows": int(len(train_full)),
        },
        "tested_on": {
            "start": str(test["Date"].min().date()),
            "end": str(test["Date"].max().date()),
            "rows": int(len(test)),
        },
        "test_metrics": model_metrics,
        "data_source": "SYNTHETIC dataset generated by src/data_processing/generate_dataset.py",
        "forecast_type": "one-day-ahead (uses real sales up to the previous day)",
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    # Reload check: a saved model must give the same predictions
    loaded = joblib.load(MODEL_PATH)
    if not np.allclose(loaded.predict(X_test), raw_predictions):
        raise RuntimeError("Reload check FAILED: saved model gives different predictions.")

    print("\nReload check passed: saved model gives identical predictions.")
    print(f"Saved model   : {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")
    print(f"Saved reports : {TEST_RESULTS_PATH.parent}")


if __name__ == "__main__":
    main()
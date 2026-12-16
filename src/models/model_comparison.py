"""
SmartBiz AI - Train models and compare them on the VALIDATION set.

Step 4: Linear Regression + Random Forest + Gradient Boosting + XGBoost,
all compared with the naive baselines. Settings are moderate defaults;
hyperparameter tuning comes in the next step.

The TEST set is not used here.

Run from the project root:
    python -m src.models.model_comparison
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS
from src.models.baselines import RESULTS_PATH as BASELINE_RESULTS_PATH
from src.models.data_split import load_feature_data, split_by_time, validate_split, get_xy
from src.models.evaluation import calculate_metrics

MODEL_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_validation_results.csv"
RANDOM_SEED = 42


def get_models():
    """Models to train and compare."""
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    }


def train_and_evaluate(models, X_train, y_train, X_valid, y_valid):
    """Train every model on train data and score it on validation data."""
    rows = []
    fitted = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start

        predictions = np.clip(model.predict(X_valid), 0, None)  # sales cannot be negative
        rows.append({"Model": name, **calculate_metrics(y_valid, predictions)})
        fitted[name] = model
        print(f"Trained {name:20s} in {seconds:6.1f} seconds")
    return pd.DataFrame(rows).set_index("Model").round(3), fitted


def print_feature_importance(model, model_name, top_n=8):
    """Show the most important features for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        return
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    top = importance.sort_values(ascending=False).head(top_n)
    print(f"\nTop {top_n} important features for {model_name}:")
    print(top.round(3).to_string())


def main():
    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    X_train, y_train = get_xy(train)
    X_valid, y_valid = get_xy(valid)

    results, fitted = train_and_evaluate(get_models(), X_train, y_train, X_valid, y_valid)

    if not BASELINE_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Baseline results not found at {BASELINE_RESULTS_PATH}. "
            "Run: python -m src.models.baselines"
        )
    baseline_results = pd.read_csv(BASELINE_RESULTS_PATH, index_col=0)
    combined = pd.concat([baseline_results, results]).sort_values("MAE")

    print("\nVALIDATION RESULTS (sorted by MAE, lower is better)")
    print("-" * 80)
    print(combined.to_string())
    print("-" * 80)

    best_baseline_mae = baseline_results["MAE"].min()
    best_model_name = results["MAE"].idxmin()
    best_model_mae = results["MAE"].min()
    change = (best_baseline_mae - best_model_mae) / best_baseline_mae * 100

    print(f"Best baseline MAE : {best_baseline_mae}")
    print(f"Best model        : {best_model_name} (MAE = {best_model_mae})")
    if change > 0:
        print(f"The best model has {change:.1f}% lower MAE than the best baseline.")
    else:
        print(f"The best model is {abs(change):.1f}% WORSE than the best baseline.")

    print_feature_importance(fitted[best_model_name], best_model_name)

    MODEL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(MODEL_RESULTS_PATH)
    print(f"\nSaved: {MODEL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
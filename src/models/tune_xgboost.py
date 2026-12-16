"""
SmartBiz AI - Hyperparameter tuning for XGBoost.

* Search runs on the TRAIN set only, using TimeSeriesSplit (each fold trains
  on earlier dates and checks on later dates).
* The VALIDATION set is used once at the end to compare tuned vs default.
* The TEST set is not used.

Run from the project root:
    python -m src.models.tune_xgboost
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from src.data_processing.data_loader import PROJECT_ROOT
from src.models.data_split import get_xy, load_feature_data, split_by_time, validate_split
from src.models.evaluation import calculate_metrics
from src.models.model_comparison import MODEL_RESULTS_PATH, RANDOM_SEED

N_ITER = 25          # number of random combinations to try
N_SPLITS = 3         # time-ordered cross-validation folds
BEST_PARAMS_PATH = PROJECT_ROOT / "models" / "xgboost_best_params.json"

PARAM_SPACE = {
    "n_estimators": [200, 400, 600, 800],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1, 5, 10],
    "objective": ["reg:squarederror", "count:poisson"],
}


def run_search(X_train, y_train):
    """Search for the best XGBoost settings using time-ordered cross-validation."""
    search = RandomizedSearchCV(
        estimator=XGBRegressor(n_jobs=-1, random_state=RANDOM_SEED),
        param_distributions=PARAM_SPACE,
        n_iter=N_ITER,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=N_SPLITS),
        random_state=RANDOM_SEED,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def to_python(value):
    """Convert numpy numbers so they can be saved as JSON."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def main():
    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    # TimeSeriesSplit needs rows in date order
    train_sorted = train.sort_values(["Date", "Product_ID"]).reset_index(drop=True)
    X_train, y_train = get_xy(train_sorted)
    X_valid, y_valid = get_xy(valid)

    print(f"Trying {N_ITER} combinations x {N_SPLITS} folds = {N_ITER * N_SPLITS} model fits...")
    start = time.perf_counter()
    search = run_search(X_train, y_train)
    minutes = (time.perf_counter() - start) / 60
    print(f"Search finished in {minutes:.1f} minutes.\n")

    # Top 5 combinations by cross-validation MAE
    trials = pd.DataFrame(search.cv_results_)
    trials["cv_mae"] = -trials["mean_test_score"]
    columns = ["cv_mae", "param_objective", "param_max_depth",
               "param_learning_rate", "param_n_estimators"]
    print("TOP 5 COMBINATIONS (cross-validation MAE on train data, lower is better)")
    print(trials.sort_values("cv_mae").head(5)[columns].round(3).to_string(index=False))

    print("\nBest settings found:")
    for key, value in search.best_params_.items():
        print(f"  {key:18s}: {value}")
    print(f"Best cross-validation MAE: {-search.best_score_:.3f}")

    # Final check on the validation set
    tuned_predictions = np.clip(search.best_estimator_.predict(X_valid), 0, None)
    tuned_metrics = calculate_metrics(y_valid, tuned_predictions)

    default_metrics = pd.read_csv(MODEL_RESULTS_PATH, index_col=0).loc["XGBoost"].to_dict()

    comparison = pd.DataFrame(
        {"XGBoost (default)": default_metrics, "XGBoost (tuned)": tuned_metrics}
    ).T.round(3)

    print("\nVALIDATION COMPARISON")
    print("-" * 70)
    print(comparison.to_string())
    print("-" * 70)

    default_mae = float(default_metrics["MAE"])
    tuned_mae = float(tuned_metrics["MAE"])
    change = (default_mae - tuned_mae) / default_mae * 100
    if change > 0:
        print(f"Tuned model is better: MAE is {change:.1f}% lower than the default XGBoost.")
    else:
        print(f"Tuned model is NOT better: MAE is {abs(change):.1f}% higher than the default XGBoost.")
        print("In that case the default settings should be kept.")

    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_params": search.best_params_,
        "cv_mae_train": float(-search.best_score_),
        "validation_mae_tuned": tuned_mae,
        "validation_mae_default": default_mae,
        "tuned_is_better": bool(change > 0),
    }
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=to_python)
    print(f"\nSaved: {BEST_PARAMS_PATH}")


if __name__ == "__main__":
    main()
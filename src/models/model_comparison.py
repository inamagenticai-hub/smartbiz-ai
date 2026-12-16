"""
SmartBiz AI - Train models and compare them on the VALIDATION set.

Step 3: Linear Regression compared with the naive baselines.
More models (Random Forest, Gradient Boosting, XGBoost) are added in
later steps by updating get_models().

The TEST set is not used here.

Run from the project root:
    python -m src.models.model_comparison
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS
from src.models.baselines import RESULTS_PATH as BASELINE_RESULTS_PATH
from src.models.data_split import load_feature_data, split_by_time, validate_split, get_xy
from src.models.evaluation import calculate_metrics

MODEL_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_validation_results.csv"


def get_models():
    """Models to train. Add new models here in later steps."""
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    }


def train_and_evaluate(models, X_train, y_train, X_valid, y_valid):
    """Train every model on train data and score it on validation data."""
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = np.clip(model.predict(X_valid), 0, None)  # sales cannot be negative
        rows.append({"Model": name, **calculate_metrics(y_valid, predictions)})
        fitted[name] = model
    return pd.DataFrame(rows).set_index("Model").round(3), fitted


def print_linear_coefficients(model, top_n=8):
    """Show which features the linear model gives the largest weights."""
    coefficients = pd.Series(
        model.named_steps["linearregression"].coef_, index=FEATURE_COLUMNS
    )
    top = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index).head(top_n)
    print(f"\nTop {top_n} features by weight size (features are scaled, so weights are comparable):")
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

    print("VALIDATION RESULTS (sorted by MAE, lower is better)")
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
        print(f"The model has {change:.1f}% lower MAE than the best baseline.")
    else:
        print(f"The model is {abs(change):.1f}% WORSE than the best baseline.")

    if "Linear Regression" in fitted:
        print_linear_coefficients(fitted["Linear Regression"])

    MODEL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(MODEL_RESULTS_PATH)
    print(f"\nSaved: {MODEL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
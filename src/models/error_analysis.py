"""
SmartBiz AI - Error analysis of the final saved model on the TEST set.

This script only EXPLAINS the model's mistakes (charts and tables).
It does not change or retrain the model.

Run from the project root:
    python -m src.models.error_analysis
"""

import matplotlib

matplotlib.use("Agg")  # save charts to files, do not open windows

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_processing.data_loader import PROJECT_ROOT
from src.features.feature_engineering import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.data_split import get_xy, load_feature_data, split_by_time, validate_split
from src.models.evaluation import wape
from src.models.final_evaluation import MODEL_PATH

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
PRODUCT_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_test_results_by_product.csv"

sns.set_theme(style="whitegrid")


def save_figure(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {filename}")


def group_report(df, column):
    """MAE, WAPE and bias for each value of a column."""
    rows = []
    for key, part in df.groupby(column):
        rows.append({
            column: key,
            "Rows": len(part),
            "Avg_Units": part[TARGET_COLUMN].mean(),
            "MAE": part["AbsError"].mean(),
            "WAPE_%": wape(part[TARGET_COLUMN], part["Prediction"]),
            "Bias": part["Error"].mean(),
        })
    return pd.DataFrame(rows).set_index(column).round(3)


def chart_daily_totals(test_eval):
    daily = test_eval.groupby("Date")[[TARGET_COLUMN, "Prediction"]].sum()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily.index, daily[TARGET_COLUMN], label="Actual", color="#2563eb", linewidth=1.5)
    ax.plot(daily.index, daily["Prediction"], label="Predicted", color="#f59e0b", linewidth=1.5)
    ax.set_title("Total Daily Units Sold (all 50 products): Actual vs Predicted, Test Period")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units sold")
    ax.legend()
    save_figure(fig, "08_daily_actual_vs_predicted.png")
    return wape(daily[TARGET_COLUMN], daily["Prediction"])


def chart_scatter(test_eval):
    sample = test_eval.sample(n=3000, random_state=42)
    limit = float(max(sample[TARGET_COLUMN].max(), sample["Prediction"].max()))
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(sample[TARGET_COLUMN], sample["Prediction"], s=8, alpha=0.3, color="#10b981")
    ax.plot([0, limit], [0, limit], color="#ef4444", linestyle="--", label="Perfect prediction")
    ax.set_title("Actual vs Predicted Units (random sample of 3000 test rows)")
    ax.set_xlabel("Actual units sold")
    ax.set_ylabel("Predicted units")
    ax.legend()
    save_figure(fig, "09_actual_vs_predicted_scatter.png")


def chart_error_distribution(test_eval):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(test_eval["Error"], bins=60, color="#8b5cf6", ax=ax)
    ax.axvline(0, color="#ef4444", linestyle="--")
    ax.set_title("Prediction Error Distribution (predicted minus actual)")
    ax.set_xlabel("Error in units (negative = under-predicted)")
    save_figure(fig, "10_error_distribution.png")


def chart_worst_products(product_report):
    worst = product_report["WAPE_%"].nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(worst.index, worst.values, color="#ef4444")
    ax.set_title("10 Products with the Highest Relative Error (WAPE %) on Test Data")
    ax.set_xlabel("WAPE %")
    save_figure(fig, "11_worst_products_wape.png")


def chart_feature_importance(model):
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    top = importance.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#2563eb")
    ax.set_title("Top 12 Features of the Final XGBoost Model")
    ax.set_xlabel("Relative importance")
    save_figure(fig, "12_final_feature_importance.png")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. "
            "Run: python -m src.models.final_evaluation"
        )
    model = joblib.load(MODEL_PATH)

    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    X_test, _ = get_xy(test)
    test_eval = test.copy()
    test_eval["Prediction"] = np.clip(model.predict(X_test), 0, None)
    test_eval["Error"] = test_eval["Prediction"] - test_eval[TARGET_COLUMN]
    test_eval["AbsError"] = test_eval["Error"].abs()
    test_eval["Stockout_Lag_1"] = test_eval["Stockout_Lag_1"].astype(int)

    print(f"Loaded saved model and {len(test_eval)} test rows.\n")

    daily_wape = chart_daily_totals(test_eval)
    chart_scatter(test_eval)
    chart_error_distribution(test_eval)

    product_report = group_report(test_eval, "Product_Name")
    chart_worst_products(product_report)
    chart_feature_importance(model)

    PRODUCT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    product_report.to_csv(PRODUCT_RESULTS_PATH)

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS FINDINGS")
    print("=" * 70)

    row_wape = wape(test_eval[TARGET_COLUMN], test_eval["Prediction"])
    print(f"1. WAPE per product-day (each row)      : {row_wape:.1f}%")
    print(f"   WAPE of TOTAL daily units (all items): {daily_wape:.1f}%")
    print("   (Errors of different products partly cancel out when totals are used.)")

    print(f"\n2. Share of predictions BELOW actual    : {(test_eval['Error'] < 0).mean() * 100:.1f}%")
    print(f"   Share of predictions ABOVE actual    : {(test_eval['Error'] > 0).mean() * 100:.1f}%")

    print("\n3. Error when yesterday was a stockout (1) vs not (0):")
    print(group_report(test_eval, "Stockout_Lag_1").to_string())

    print("\n4. Error on promotion days (1) vs normal days (0):")
    print(group_report(test_eval, "Promotion").to_string())

    print("\n5. Five products with the LOWEST relative error (WAPE %):")
    print(product_report.sort_values("WAPE_%").head(5).to_string())

    print("\n6. Five products with the HIGHEST relative error (WAPE %):")
    print(product_report.sort_values("WAPE_%", ascending=False).head(5).to_string())

    print(f"\nSaved product-level results: {PRODUCT_RESULTS_PATH}")


if __name__ == "__main__":
    main()
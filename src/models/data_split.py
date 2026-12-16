"""
SmartBiz AI - Chronological train / validation / test split.

Time series data must be split by DATE, never randomly. The model learns
from the past (train), is tuned on a later period (validation) and is
judged once at the end on the latest period (test).

Run from the project root to see a split summary:
    python -m src.models.data_split
"""

import pandas as pd

from src.features.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURES_PATH,
    TARGET_COLUMN,
)

TRAIN_END = pd.Timestamp("2025-03-31")
VALID_END = pd.Timestamp("2025-06-30")


def load_feature_data(path=FEATURES_PATH):
    """Load the feature table created in Phase 7."""
    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found at {path}. "
            "Run: python -m src.features.feature_engineering"
        )
    return pd.read_csv(path, parse_dates=["Date"])


def split_by_time(df):
    """Split into (train, validation, test) using dates only."""
    train = df[df["Date"] <= TRAIN_END].copy()
    valid = df[(df["Date"] > TRAIN_END) & (df["Date"] <= VALID_END)].copy()
    test = df[df["Date"] > VALID_END].copy()
    return train, valid, test


def get_xy(df):
    """Return (features, target) from a split dataframe."""
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


def validate_split(train, valid, test, full_df):
    """Stop with a clear error if the split is not safe."""
    problems = []

    for name, part in [("train", train), ("validation", valid), ("test", test)]:
        if part.empty:
            problems.append(f"{name} set is empty.")

    if not problems:
        if not train["Date"].max() < valid["Date"].min():
            problems.append("Train and validation dates overlap.")
        if not valid["Date"].max() < test["Date"].min():
            problems.append("Validation and test dates overlap.")

        if len(train) + len(valid) + len(test) != len(full_df):
            problems.append("Some rows were lost or duplicated during the split.")

        all_products = set(full_df["Product_ID"].unique())
        for name, part in [("train", train), ("validation", valid), ("test", test)]:
            if set(part["Product_ID"].unique()) != all_products:
                problems.append(f"Some products are missing from the {name} set.")

    if problems:
        raise ValueError("Split validation failed: " + " | ".join(problems))


def main():
    df = load_feature_data()
    train, valid, test = split_by_time(df)
    validate_split(train, valid, test, df)

    summary = pd.DataFrame(
        {
            "rows": [len(train), len(valid), len(test)],
            "share_percent": [round(len(p) / len(df) * 100, 1) for p in (train, valid, test)],
            "start_date": [p["Date"].min().date() for p in (train, valid, test)],
            "end_date": [p["Date"].max().date() for p in (train, valid, test)],
        },
        index=["train", "validation", "test"],
    )

    print("CHRONOLOGICAL SPLIT SUMMARY")
    print("-" * 60)
    print(summary.to_string())
    print("-" * 60)
    print(f"Total rows: {len(df)} | Features: {len(FEATURE_COLUMNS)} | Target: {TARGET_COLUMN}")
    print("Average daily units sold (target) per split:")
    for name, part in [("train", train), ("validation", valid), ("test", test)]:
        print(f"  {name:11s}: {part[TARGET_COLUMN].mean():.2f}")
    print("Validation passed: no date overlap, no lost rows, all 50 products in every split.")


if __name__ == "__main__":
    main()
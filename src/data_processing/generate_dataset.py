"""
SmartBiz AI - Synthetic dataset generator.

IMPORTANT: The data produced here is SYNTHETIC (computer generated).
It is NOT real business data. It is built to behave like a realistic
retail inventory + sales system so that ML and inventory logic can be
developed and evaluated honestly.

Run from the project root:
    python src\\data_processing\\generate_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
SEED = 42
START_DATE = "2024-01-01"
END_DATE = "2025-12-31"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = OUTPUT_DIR / "smartbiz_inventory_sales_raw.csv"
NOTE_PATH = OUTPUT_DIR / "DATASET_NOTE.txt"

# Monday = 0 ... Sunday = 6 (weekends sell more in retail)
WEEKDAY_FACTOR = np.array([0.90, 0.90, 0.95, 1.00, 1.15, 1.30, 1.20])

PRODUCT_NAMES = {
    "Grocery": [
        "Basmati Rice 5kg", "Wheat Flour 10kg", "Cooking Oil 3L", "Sugar 1kg",
        "Red Lentils 1kg", "Black Tea 430g", "Salt 800g", "Chickpeas 1kg",
        "Spaghetti Pasta 500g", "Tomato Ketchup 800g",
    ],
    "Beverages": [
        "Mineral Water 1.5L", "Cola Drink 1.5L", "Orange Juice 1L",
        "Energy Drink 250ml", "Green Tea Pack", "Mango Juice 1L",
        "Lemon Soda 1.5L", "Iced Coffee Can", "Milk 1L", "Sports Drink 500ml",
    ],
    "Pharmacy": [
        "Paracetamol 500mg Strip", "Cough Syrup 120ml", "Vitamin C Tablets",
        "Antiseptic Liquid 250ml", "Bandage Roll", "Hand Sanitizer 500ml",
        "ORS Sachets", "Digital Thermometer", "Antacid Tablets",
        "Pain Relief Gel",
    ],
    "Household": [
        "Dishwashing Liquid 750ml", "Laundry Detergent 2kg", "Floor Cleaner 1L",
        "Toilet Cleaner 500ml", "Tissue Box 200 Pulls", "Garbage Bags Roll",
        "Kitchen Towel Roll", "Glass Cleaner 500ml", "Sponge Scrub Pack",
        "Air Freshener 300ml",
    ],
    "Personal Care": [
        "Shampoo 400ml", "Toothpaste 150g", "Toothbrush Medium",
        "Hand Wash 500ml", "Body Lotion 400ml", "Face Wash 100ml",
        "Deodorant Spray 150ml", "Hair Oil 200ml", "Shaving Foam 200g",
        "Sunscreen SPF50 100ml",
    ],
}

# price = selling price range, demand = average units per day range,
# season = monthly demand multipliers (Jan..Dec), cost_ratio = cost / price
CATEGORY_CONFIG = {
    "Grocery": {
        "price": (80, 2200), "demand": (20, 60), "cost_ratio": (0.80, 0.90),
        "season": [1.00, 0.98, 1.10, 1.12, 1.00, 0.97, 0.97, 0.98, 1.00, 1.02, 1.05, 1.12],
        "suppliers": ["Greenfield Foods Ltd", "Metro Wholesale Traders", "City Mart Distributors"],
    },
    "Beverages": {
        "price": (60, 400), "demand": (25, 80), "cost_ratio": (0.75, 0.88),
        "season": [0.75, 0.80, 0.95, 1.15, 1.35, 1.45, 1.40, 1.30, 1.10, 0.95, 0.80, 0.80],
        "suppliers": ["Sunrise Imports", "Metro Wholesale Traders", "Prime Supply House"],
    },
    "Pharmacy": {
        "price": (40, 900), "demand": (10, 40), "cost_ratio": (0.70, 0.85),
        "season": [1.25, 1.15, 1.00, 0.92, 0.90, 0.90, 0.95, 0.95, 1.00, 1.05, 1.15, 1.25],
        "suppliers": ["Crescent Pharma Supplies", "Alpha Distribution Co"],
    },
    "Household": {
        "price": (100, 1500), "demand": (8, 30), "cost_ratio": (0.70, 0.85),
        "season": [0.95, 0.95, 1.00, 1.05, 1.00, 0.95, 0.95, 1.00, 1.00, 1.05, 1.10, 1.20],
        "suppliers": ["Prime Supply House", "National Trade Link", "City Mart Distributors"],
    },
    "Personal Care": {
        "price": (120, 1200), "demand": (10, 35), "cost_ratio": (0.65, 0.80),
        "season": [1.00, 1.00, 1.05, 1.05, 1.00, 0.95, 0.95, 1.00, 1.00, 1.05, 1.10, 1.15],
        "suppliers": ["Alpha Distribution Co", "Sunrise Imports", "National Trade Link"],
    },
}

# Typical supplier lead time in days (fictional suppliers)
SUPPLIER_LEAD_TIME = {
    "Greenfield Foods Ltd": 4,
    "Metro Wholesale Traders": 6,
    "City Mart Distributors": 3,
    "Sunrise Imports": 12,
    "Prime Supply House": 7,
    "Crescent Pharma Supplies": 5,
    "Alpha Distribution Co": 9,
    "National Trade Link": 14,
}

# How well the business set its ordering rules (hidden, NOT saved in the CSV)
# (safety factor on lead-time demand, days of demand per order)
ORDER_POLICY = {
    "good": (1.3, 14),
    "under": (0.7, 8),    # tends to cause stockouts
    "over": (1.8, 40),    # tends to cause overstock
}


# ----------------------------------------------------------------------
# Step 1: product catalog
# ----------------------------------------------------------------------
def build_product_catalog(rng):
    """Create one row of settings for each of the 50 products."""
    products = []
    product_number = 1
    for category, names in PRODUCT_NAMES.items():
        cfg = CATEGORY_CONFIG[category]
        for name in names:
            supplier = str(rng.choice(cfg["suppliers"]))
            base_price = round(float(rng.uniform(*cfg["price"])), 2)
            avg_demand = float(rng.uniform(*cfg["demand"]))
            lead_time = int(np.clip(SUPPLIER_LEAD_TIME[supplier] + rng.integers(-1, 2), 2, 21))
            policy = str(rng.choice(["good", "under", "over"], p=[0.6, 0.2, 0.2]))
            safety_factor, cover_days = ORDER_POLICY[policy]

            products.append({
                "product_id": f"P{product_number:03d}",
                "product_name": name,
                "category": category,
                "supplier": supplier,
                "base_price": base_price,
                "unit_cost": round(base_price * float(rng.uniform(*cfg["cost_ratio"])), 2),
                "avg_demand": avg_demand,
                "growth": float(rng.uniform(-0.05, 0.20)),
                "discount": float(rng.uniform(0.10, 0.25)),
                "lead_time": lead_time,
                "reorder_level": int(np.ceil(avg_demand * lead_time * safety_factor)),
                "order_qty": int(np.ceil(avg_demand * cover_days)),
            })
            product_number += 1
    return products


# ----------------------------------------------------------------------
# Step 2: simulate one product day by day
# ----------------------------------------------------------------------
def simulate_product(product, dates, rng):
    """Simulate demand, prices, promotions and stock for one product."""
    n_days = len(dates)
    t = np.arange(n_days)
    season = np.array(CATEGORY_CONFIG[product["category"]]["season"])[dates.month.values - 1]
    weekday = WEEKDAY_FACTOR[dates.dayofweek.values]
    trend = 1 + product["growth"] * t / 365

    # Promotions: 16 random windows of 5-10 days
    promo = np.zeros(n_days, dtype=int)
    for _ in range(16):
        start = int(rng.integers(0, n_days - 10))
        promo[start:start + int(rng.integers(5, 11))] = 1

    discount = product["discount"]
    price = product["base_price"] * (1 + 0.06 * t / 365) * (1 - discount * promo)
    price = np.round(price, 2)

    # Daily demand = pattern x random noise, then Poisson counts
    lam = product["avg_demand"] * weekday * season * trend * (1 + 3 * discount * promo)
    lam = lam * rng.gamma(25, 1 / 25, size=n_days)
    demand = rng.poisson(lam)

    # Inventory simulation
    stock = product["reorder_level"] + product["order_qty"]
    on_order = 0
    pipeline = {}  # arrival day -> quantity
    units_sold = np.zeros(n_days, dtype=int)
    closing_stock = np.zeros(n_days, dtype=int)

    for d in range(n_days):
        arrived = pipeline.pop(d, 0)
        stock += arrived
        on_order -= arrived

        sold = int(min(demand[d], stock))  # cannot sell more than we have
        stock -= sold
        units_sold[d] = sold
        closing_stock[d] = stock

        if stock + on_order <= product["reorder_level"]:
            delay = max(1, product["lead_time"] + int(rng.choice([-1, 0, 0, 1, 2])))
            arrival_day = d + delay
            pipeline[arrival_day] = pipeline.get(arrival_day, 0) + product["order_qty"]
            on_order += product["order_qty"]

    return pd.DataFrame({
        "Date": dates,
        "Product_ID": product["product_id"],
        "Product_Name": product["product_name"],
        "Category": product["category"],
        "Units_Sold": units_sold,
        "Unit_Price": price,
        "Revenue": np.round(units_sold * price, 2),
        "Available_Stock": closing_stock,
        "Supplier": product["supplier"],
        "Lead_Time_Days": product["lead_time"],
        "Reorder_Level": product["reorder_level"],
        "Inventory_Cost": product["unit_cost"],
        "Promotion": promo,
    })


# ----------------------------------------------------------------------
# Step 3: add realistic data problems (for the cleaning phase)
# ----------------------------------------------------------------------
def add_data_quality_issues(df, rng):
    """Inject missing values, messy text and duplicate rows."""
    n = len(df)

    def pick(fraction):
        return rng.choice(df.index.values, size=int(round(n * fraction)), replace=False)

    df.loc[pick(0.007), "Unit_Price"] = np.nan
    df.loc[pick(0.005), "Supplier"] = np.nan
    df.loc[pick(0.005), "Available_Stock"] = np.nan

    messy_idx = pick(0.003)
    df.loc[messy_idx, "Category"] = df.loc[messy_idx, "Category"].str.upper()

    duplicates = df.loc[pick(0.003)]
    df = pd.concat([df, duplicates], ignore_index=True)
    df = df.sort_values(["Date", "Product_ID"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    products = build_product_catalog(rng)
    frames = [simulate_product(p, dates, rng) for p in products]
    df = pd.concat(frames, ignore_index=True)

    stockout_share = (df["Available_Stock"] == 0).mean() * 100
    df = add_data_quality_issues(df, rng)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    NOTE_PATH.write_text(
        "SmartBiz AI dataset note\n"
        "========================\n"
        "This dataset is SYNTHETIC (generated by src/data_processing/generate_dataset.py).\n"
        "It is not real business data. All supplier and product details are fictional.\n"
        f"Random seed: {SEED}\n",
        encoding="utf-8",
    )

    print("Dataset created (SYNTHETIC data)")
    print(f"File           : {OUTPUT_PATH}")
    print(f"Rows           : {len(df)}")
    print(f"Products       : {df['Product_ID'].nunique()}")
    print(f"Date range     : {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Duplicate rows : {int(df.duplicated().sum())}")
    print(f"Stockout days  : {stockout_share:.2f}% of product-days (closing stock = 0)")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
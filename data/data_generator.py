"""
data_generator.py
-----------------
Generates synthetic retail sales time-series data for the demand forecasting system.
Includes realistic patterns: trend, seasonality, promotions, holidays, price elasticity.

Author: Demand Forecasting System
Purpose: B.Tech Major Project — synthetic dataset generation
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_retail_dataset(
    n_products: int = 5,
    n_stores: int = 3,
    start_date: str = "2021-01-01",
    end_date: str = "2023-12-31",
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic retail sales dataset with realistic temporal patterns.

    Parameters
    ----------
    n_products : int
        Number of unique product IDs
    n_stores : int
        Number of unique store IDs
    start_date : str
        Start date for the time series
    end_date : str
        End date for the time series
    random_seed : int
        Seed for reproducibility

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Date, Product_ID, Store_ID, Sales, Price, Promotion, Holiday
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    # ── Date range ──────────────────────────────────────────────────────────
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(dates)

    # ── Holiday calendar (US-style simplified) ──────────────────────────────
    holiday_dates = set()
    for year in range(2021, 2024):
        holiday_dates.update([
            f"{year}-01-01",  # New Year
            f"{year}-07-04",  # Independence Day
            f"{year}-11-25",  # Thanksgiving (approx)
            f"{year}-12-25",  # Christmas
            f"{year}-12-31",  # New Year's Eve
            f"{year}-02-14",  # Valentine's Day
            f"{year}-10-31",  # Halloween
        ])

    records = []

    for p in range(1, n_products + 1):
        for s in range(1, n_stores + 1):

            # ── Base demand parameters (vary by product/store) ───────────────
            base_demand = np.random.uniform(50, 200)
            trend_slope = np.random.uniform(-0.02, 0.08)  # slight upward trend
            price_base = np.random.uniform(10, 100)
            price_elasticity = np.random.uniform(-1.5, -0.5)  # negative: higher price → lower demand

            for i, date in enumerate(dates):
                # ── Trend component ──────────────────────────────────────────
                trend = base_demand + trend_slope * i

                # ── Weekly seasonality (weekend boost) ───────────────────────
                dow = date.dayofweek  # 0=Mon, 6=Sun
                weekly_effect = 1.0 + 0.25 * (dow >= 5)  # 25% boost on weekends

                # ── Annual seasonality (holiday season surge) ─────────────────
                doy = date.dayofyear
                annual_effect = 1.0 + 0.3 * np.sin(2 * np.pi * (doy - 80) / 365)

                # ── Monthly seasonality ───────────────────────────────────────
                month = date.month
                monthly_effect = 1.0 + 0.15 * np.sin(2 * np.pi * month / 12)

                # ── Holiday effect ────────────────────────────────────────────
                is_holiday = int(date.strftime("%Y-%m-%d") in holiday_dates)
                holiday_effect = 1.5 if is_holiday else 1.0

                # ── Promotion (random ~20% of days) ──────────────────────────
                is_promo = int(np.random.random() < 0.20)
                promo_effect = 1.35 if is_promo else 1.0

                # ── Price (varies ±15% around base, lower on promo) ──────────
                price_var = np.random.normal(0, 0.05)
                price = price_base * (1 + price_var) * (0.85 if is_promo else 1.0)
                price = max(price, 1.0)

                # ── Price elasticity effect ───────────────────────────────────
                price_ratio = price / price_base
                price_effect = price_ratio ** price_elasticity

                # ── Combine all effects ───────────────────────────────────────
                demand = (
                    trend
                    * weekly_effect
                    * annual_effect
                    * monthly_effect
                    * holiday_effect
                    * promo_effect
                    * price_effect
                )

                # ── Add noise ─────────────────────────────────────────────────
                noise = np.random.normal(1.0, 0.08)
                demand = max(0, demand * noise)

                records.append({
                    "Date": date,
                    "Product_ID": f"PROD_{p:03d}",
                    "Store_ID": f"STORE_{s:02d}",
                    "Sales": round(demand, 2),
                    "Price": round(price, 2),
                    "Promotion": is_promo,
                    "Holiday": is_holiday,
                })

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Product_ID", "Store_ID", "Date"]).reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = generate_retail_dataset()
    df.to_csv("sample_retail_data.csv", index=False)
    print(f"Generated dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(df.head())

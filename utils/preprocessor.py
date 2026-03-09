"""
preprocessor.py
---------------
Data preprocessing and feature engineering pipeline for demand forecasting.
Handles missing values, outlier detection, and creates temporal + lag features.

Author: Demand Forecasting System
Purpose: B.Tech Major Project — feature engineering & preprocessing
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import warnings
warnings.filterwarnings("ignore")


class DataPreprocessor:
    """
    End-to-end preprocessing pipeline for retail time-series data.

    Responsibilities:
    - Schema validation
    - Missing value imputation
    - Outlier detection (IQR + Z-score methods)
    - Temporal feature extraction
    - Lag feature engineering
    - Rolling window statistics
    - Fourier features for seasonality
    """

    REQUIRED_COLUMNS = ["Date", "Product_ID", "Store_ID", "Sales", "Price", "Promotion", "Holiday"]

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns: list = []
        self.outlier_mask: Optional[pd.Series] = None

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────────

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """Check that all required columns are present."""
        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            return False, f"Missing columns: {missing}"
        return True, "Schema valid"

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full cleaning pipeline:
        1. Parse dates
        2. Drop duplicates
        3. Impute missing values
        4. Clip negative sales
        """
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.drop_duplicates()

        # ── Impute numeric columns with median ──────────────────────────────
        for col in ["Sales", "Price"]:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        # ── Fill categorical flags with 0 ───────────────────────────────────
        for col in ["Promotion", "Holiday"]:
            df[col] = df[col].fillna(0).astype(int)

        # ── Sales cannot be negative ─────────────────────────────────────────
        df["Sales"] = df["Sales"].clip(lower=0)

        return df.sort_values(["Product_ID", "Store_ID", "Date"]).reset_index(drop=True)

    def detect_outliers(self, df: pd.DataFrame, method: str = "iqr") -> pd.Series:
        """
        Flag statistical outliers in Sales column.

        Parameters
        ----------
        method : str
            'iqr' or 'zscore'

        Returns
        -------
        pd.Series of bool — True = outlier
        """
        if method == "iqr":
            Q1 = df["Sales"].quantile(0.25)
            Q3 = df["Sales"].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            mask = (df["Sales"] < lower) | (df["Sales"] > upper)
        elif method == "zscore":
            z = np.abs((df["Sales"] - df["Sales"].mean()) / df["Sales"].std())
            mask = z > 3.0
        else:
            raise ValueError(f"Unknown method: {method}")

        self.outlier_mask = mask
        return mask

    def engineer_features(self, df: pd.DataFrame, target_col: str = "Sales") -> pd.DataFrame:
        """
        Full feature engineering pipeline applied per (Product_ID, Store_ID) group.

        Features created:
        - Time: year, month, week, dayofweek, dayofyear, quarter, is_weekend
        - Lag: lag_1, lag_7, lag_14, lag_30
        - Rolling: rolling_mean_7, rolling_std_7, rolling_mean_30
        - Fourier: sin/cos terms for weekly & annual cycles
        - Interaction: price × promotion
        """
        df = df.copy()
        df = df.sort_values(["Product_ID", "Store_ID", "Date"]).reset_index(drop=True)

        # ── Temporal features ────────────────────────────────────────────────
        df["year"]       = df["Date"].dt.year
        df["month"]      = df["Date"].dt.month
        df["week"]       = df["Date"].dt.isocalendar().week.astype(int)
        df["dayofweek"]  = df["Date"].dt.dayofweek
        df["dayofyear"]  = df["Date"].dt.dayofyear
        df["quarter"]    = df["Date"].dt.quarter
        df["is_weekend"] = (df["Date"].dt.dayofweek >= 5).astype(int)

        # ── Fourier features (capture seasonality without one-hot encoding) ──
        df["sin_week"]  = np.sin(2 * np.pi * df["dayofweek"] / 7)
        df["cos_week"]  = np.cos(2 * np.pi * df["dayofweek"] / 7)
        df["sin_year"]  = np.sin(2 * np.pi * df["dayofyear"] / 365)
        df["cos_year"]  = np.cos(2 * np.pi * df["dayofyear"] / 365)
        df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
        df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)

        # ── Lag & rolling features (grouped by product-store) ────────────────
        group_cols = ["Product_ID", "Store_ID"]
        grp = df.groupby(group_cols)[target_col]

        for lag in [1, 7, 14, 30]:
            df[f"lag_{lag}"] = grp.shift(lag)

        for window in [7, 14, 30]:
            df[f"rolling_mean_{window}"] = grp.shift(1).rolling(window).mean().values
            df[f"rolling_std_{window}"]  = grp.shift(1).rolling(window).std().values

        # ── Price features ───────────────────────────────────────────────────
        df["price_log"]        = np.log1p(df["Price"])
        df["price_promo"]      = df["Price"] * df["Promotion"]   # interaction term
        df["price_rolling_7"]  = df.groupby(group_cols)["Price"].transform(
            lambda x: x.shift(1).rolling(7).mean()
        )

        # ── Drop NaN rows from lag features (first ~30 rows per group) ───────
        lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("rolling_")]
        df = df.dropna(subset=lag_cols).reset_index(drop=True)

        return df

    def get_feature_matrix(
        self,
        df: pd.DataFrame,
        target_col: str = "Sales",
        exclude_cols: Optional[list] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Return X (features) and y (target) for model training.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered dataframe
        target_col : str
            Column name of the target variable
        exclude_cols : list
            Additional columns to exclude from X

        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
        """
        default_exclude = ["Date", "Product_ID", "Store_ID", target_col]
        if exclude_cols:
            default_exclude += exclude_cols

        feature_cols = [c for c in df.columns if c not in default_exclude]
        self.feature_columns = feature_cols

        X = df[feature_cols]
        y = df[target_col]
        return X, y

    def get_series_for_product_store(
        self,
        df: pd.DataFrame,
        product_id: str,
        store_id: str,
    ) -> pd.DataFrame:
        """Filter dataset for a specific product-store combination."""
        mask = (df["Product_ID"] == product_id) & (df["Store_ID"] == store_id)
        return df[mask].sort_values("Date").reset_index(drop=True)

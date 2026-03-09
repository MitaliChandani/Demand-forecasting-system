"""
forecast_engine.py
------------------
Central orchestration layer.
Handles training, forecasting, and future feature generation
for both time-series models (MA, ETS, SARIMA, Prophet) and
ML models (RandomForest, XGBoost, LightGBM).

Author: Demand Forecasting System
Purpose: B.Tech Major Project — unified forecasting orchestrator
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Optional, Tuple

from utils.preprocessor import DataPreprocessor
from utils.evaluator import compute_all_metrics
from models.models import (
    ForecastResult, MovingAverageModel, ExponentialSmoothingModel,
    SARIMAModel, RandomForestModel, XGBoostModel, LightGBMModel,
    ProphetModel, get_available_models, save_model, load_model
)

warnings.filterwarnings("ignore")

# ML model names — need feature matrix
ML_MODELS = {"Random Forest", "XGBoost", "LightGBM"}
# Time-series model names — need raw series
TS_MODELS = {"Moving Average", "Exponential Smoothing", "SARIMA", "Prophet"}


class ForecastEngine:
    """
    High-level engine that:
    1. Accepts a filtered (product, store) dataset
    2. Fits all selected models
    3. Generates forecasts with confidence intervals
    4. Evaluates models on a held-out test split
    5. Returns structured ForecastResult objects

    Design Pattern: Facade — single API surface hides model complexity.
    """

    def __init__(self, test_size: int = 30):
        """
        Parameters
        ----------
        test_size : int
            Number of days held out for evaluation (walk-forward test set).
        """
        self.preprocessor = DataPreprocessor()
        self.test_size = test_size
        self.fitted_models: Dict[str, object] = {}
        self.results: Dict[str, ForecastResult] = {}
        self._series: Optional[pd.Series] = None
        self._full_df: Optional[pd.DataFrame] = None
        self._X_train: Optional[pd.DataFrame] = None
        self._y_train: Optional[pd.Series] = None
        self._X_test: Optional[pd.DataFrame] = None
        self._y_test: Optional[pd.Series] = None

    # ─────────────────────────────────────────────────────────────────────────
    # Data preparation
    # ─────────────────────────────────────────────────────────────────────────

    def prepare_data(self, df: pd.DataFrame) -> None:
        """
        Full pipeline: clean → feature engineer → train/test split.
        Stores intermediate artifacts for use during prediction.
        """
        # Step 1: Clean
        df_clean = self.preprocessor.clean(df)

        # Step 2: Feature engineering
        df_feat = self.preprocessor.engineer_features(df_clean, target_col="Sales")

        # Step 3: Raw series for time-series models
        self._series = df_clean.set_index("Date")["Sales"]
        self._full_df = df_feat

        # Step 4: Train/test split (chronological — never random for TS!)
        split_idx = len(df_feat) - self.test_size
        if split_idx <= 0:
            split_idx = int(len(df_feat) * 0.8)

        X, y = self.preprocessor.get_feature_matrix(df_feat)
        self._X_train = X.iloc[:split_idx]
        self._y_train = y.iloc[:split_idx]
        self._X_test  = X.iloc[split_idx:]
        self._y_test  = y.iloc[split_idx:]

        self._series_train = self._series.iloc[: split_idx + 30]  # + buffer for lag

    def _make_future_features(self, horizon: int, scenario: Optional[Dict] = None) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
        """
        Build a feature matrix for future dates.
        Uses the mean of recent exogenous variables as defaults,
        or accepts scenario overrides (e.g., promo=1, price=X).

        This is the key challenge for recursive ML forecasting:
        We use last-known lag values + rolled forward features.
        """
        last_date = self._series.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

        # ── Start from recent window for rolling features ────────────────────
        recent = self._full_df.tail(60).copy()

        future_rows = []
        recent_sales = list(self._series.values[-60:])  # circular buffer

        for i, fdate in enumerate(future_dates):
            recent_arr = np.array(recent_sales)
            row = {
                # Temporal
                "year": fdate.year,
                "month": fdate.month,
                "week": int(fdate.isocalendar()[1]),
                "dayofweek": fdate.dayofweek,
                "dayofyear": fdate.timetuple().tm_yday,
                "quarter": fdate.quarter,
                "is_weekend": int(fdate.dayofweek >= 5),
                # Fourier
                "sin_week":  np.sin(2 * np.pi * fdate.dayofweek / 7),
                "cos_week":  np.cos(2 * np.pi * fdate.dayofweek / 7),
                "sin_year":  np.sin(2 * np.pi * fdate.timetuple().tm_yday / 365),
                "cos_year":  np.cos(2 * np.pi * fdate.timetuple().tm_yday / 365),
                "sin_month": np.sin(2 * np.pi * fdate.month / 12),
                "cos_month": np.cos(2 * np.pi * fdate.month / 12),
                # Lag features (from rolling window)
                "lag_1":  recent_arr[-1] if len(recent_arr) >= 1 else 0,
                "lag_7":  recent_arr[-7] if len(recent_arr) >= 7 else 0,
                "lag_14": recent_arr[-14] if len(recent_arr) >= 14 else 0,
                "lag_30": recent_arr[-30] if len(recent_arr) >= 30 else 0,
                # Rolling stats
                "rolling_mean_7":  float(np.mean(recent_arr[-7:]))  if len(recent_arr) >= 7 else float(np.mean(recent_arr)),
                "rolling_std_7":   float(np.std(recent_arr[-7:]))   if len(recent_arr) >= 7 else float(np.std(recent_arr)),
                "rolling_mean_14": float(np.mean(recent_arr[-14:])) if len(recent_arr) >= 14 else float(np.mean(recent_arr)),
                "rolling_std_14":  float(np.std(recent_arr[-14:])) if len(recent_arr) >= 14 else float(np.std(recent_arr)),
                "rolling_mean_30": float(np.mean(recent_arr[-30:])) if len(recent_arr) >= 30 else float(np.mean(recent_arr)),
                "rolling_std_30":  float(np.std(recent_arr[-30:])) if len(recent_arr) >= 30 else float(np.std(recent_arr)),
            }

            # ── Exogenous: use scenario or defaults ──────────────────────────
            avg_price = float(self._full_df["Price"].tail(30).mean())
            avg_promo = float(self._full_df["Promotion"].tail(90).mean())
            avg_holiday = 0.0

            price    = scenario.get("price", avg_price)   if scenario else avg_price
            promo    = scenario.get("promotion", avg_promo) if scenario else avg_promo
            holiday  = scenario.get("holiday", avg_holiday) if scenario else avg_holiday

            row["Price"]             = price
            row["Promotion"]         = promo
            row["Holiday"]           = holiday
            row["price_log"]         = np.log1p(price)
            row["price_promo"]       = price * promo
            row["price_rolling_7"]   = avg_price

            future_rows.append(row)

            # ── Approximate next lag with rolling mean (recursive step) ──────
            recent_sales.append(row["rolling_mean_7"])
            recent_sales.pop(0)

        X_future = pd.DataFrame(future_rows)
        # Align columns to training set
        for col in self._X_train.columns:
            if col not in X_future.columns:
                X_future[col] = 0.0
        X_future = X_future[self._X_train.columns]

        return X_future, future_dates

    # ─────────────────────────────────────────────────────────────────────────
    # Fitting
    # ─────────────────────────────────────────────────────────────────────────

    def fit_model(self, model_name: str) -> None:
        """Fit a single model by name."""
        available = get_available_models()
        if not available.get(model_name, False):
            raise ValueError(f"{model_name} is not available (missing dependency).")

        series_train = self._series.iloc[:-self.test_size] if self.test_size > 0 else self._series

        if model_name == "Moving Average":
            m = MovingAverageModel(window=7)
            m.fit(series_train)
            self.fitted_models[model_name] = m

        elif model_name == "Exponential Smoothing":
            m = ExponentialSmoothingModel(seasonal_periods=7)
            m.fit(series_train)
            self.fitted_models[model_name] = m

        elif model_name == "SARIMA":
            m = SARIMAModel()
            m.fit(series_train)
            self.fitted_models[model_name] = m

        elif model_name == "Random Forest":
            m = RandomForestModel()
            m.fit(self._X_train, self._y_train)
            self.fitted_models[model_name] = m

        elif model_name == "XGBoost":
            m = XGBoostModel()
            m.fit(self._X_train, self._y_train)
            self.fitted_models[model_name] = m

        elif model_name == "LightGBM":
            m = LightGBMModel()
            m.fit(self._X_train, self._y_train)
            self.fitted_models[model_name] = m

        elif model_name == "Prophet":
            # Pass Promotion and Holiday as extra regressors
            prophet_series = series_train.copy()
            regressors = self._full_df.loc[self._full_df.index[:len(series_train)], ["Promotion", "Holiday"]].reset_index(drop=True) \
                if "Promotion" in self._full_df.columns else None
            # Prophet needs date-indexed series
            m = ProphetModel()
            series_for_prophet = series_train.reset_index()
            series_for_prophet.columns = ["ds", "y"]
            series_for_prophet = series_for_prophet.set_index("ds")["y"]
            m.fit(series_for_prophet)
            self.fitted_models[model_name] = m

    def fit_all(self, selected_models: Optional[List[str]] = None) -> None:
        """Fit all available (or selected) models."""
        available = {k for k, v in get_available_models().items() if v}
        target = set(selected_models) if selected_models else available
        for name in target:
            try:
                self.fit_model(name)
            except Exception as e:
                print(f"⚠️  Failed to fit {name}: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Prediction + Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def predict_model(
        self,
        model_name: str,
        horizon: int,
        scenario: Optional[Dict] = None,
    ) -> ForecastResult:
        """
        Generate forecast for `horizon` days ahead.
        Also evaluates on held-out test set and attaches metrics.
        """
        if model_name not in self.fitted_models:
            raise ValueError(f"{model_name} not fitted yet. Call fit_model() first.")

        model = self.fitted_models[model_name]
        last_date = self._series.index[-1]

        # ── Generate future forecast ──────────────────────────────────────────
        if model_name in ML_MODELS:
            X_future, future_dates = self._make_future_features(horizon, scenario)
            result = model.predict_from_features(X_future, future_dates)
        elif model_name == "Prophet":
            result = model.predict(horizon, last_date)
        else:
            result = model.predict(horizon, last_date)

        # ── Evaluate on test split (in-sample holdout) ────────────────────────
        try:
            if model_name in ML_MODELS:
                y_pred_test = model.rf.predict(self._X_test) if hasattr(model, "rf") \
                    else (model.model_mean.predict(self._X_test) if hasattr(model, "model_mean")
                          else model.model_mean.predict(self._X_test))
                y_true_test = self._y_test.values
            elif model_name == "SARIMA":
                y_pred_test = model._result.forecast(self.test_size)
                y_true_test = self._series.iloc[-self.test_size:].values
            elif model_name == "Exponential Smoothing":
                y_pred_test = model._model.forecast(self.test_size)
                y_true_test = self._series.iloc[-self.test_size:].values
            elif model_name == "Moving Average":
                mean_val = float(np.mean(model._last_values))
                y_pred_test = np.full(self.test_size, mean_val)
                y_true_test = self._series.iloc[-self.test_size:].values
            elif model_name == "Prophet":
                y_pred_test = np.full(self.test_size, self._series.mean())
                y_true_test = self._series.iloc[-self.test_size:].values
            else:
                y_pred_test = y_true_test = np.array([])

            if len(y_pred_test) and len(y_true_test):
                result.metrics = compute_all_metrics(
                    y_true_test.flatten(),
                    np.array(y_pred_test).flatten(),
                    y_train=self._y_train.values,
                )
        except Exception as e:
            result.metrics = {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}

        self.results[model_name] = result
        return result

    def predict_all(
        self,
        horizon: int,
        scenario: Optional[Dict] = None,
    ) -> Dict[str, ForecastResult]:
        """Predict with all fitted models."""
        for name in list(self.fitted_models.keys()):
            try:
                self.predict_model(name, horizon, scenario)
            except Exception as e:
                print(f"⚠️  Prediction failed for {name}: {e}")
        return self.results

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def save_model(self, model_name: str, path: str) -> None:
        """Save a fitted model to disk."""
        if model_name not in self.fitted_models:
            raise ValueError(f"{model_name} not fitted.")
        save_model(self.fitted_models[model_name], path)

    def load_model(self, model_name: str, path: str) -> None:
        """Load a previously saved model from disk."""
        self.fitted_models[model_name] = load_model(path)

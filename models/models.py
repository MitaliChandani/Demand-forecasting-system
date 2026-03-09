"""
models.py
---------
Collection of forecasting models with a unified interface.

Models implemented:
1. Moving Average (baseline)
2. Exponential Smoothing (Holt-Winters)
3. SARIMA (statistical)
4. Random Forest (ML)
5. XGBoost (gradient boosting)
6. LightGBM (fast gradient boosting)
7. Prophet (Facebook's time-series library)

Each model follows the ForecastModel interface:
    fit(series, exog) → self
    predict(horizon, exog) → ForecastResult

Author: Demand Forecasting System
Purpose: B.Tech Major Project — multiple model implementations
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ── Optional imports (graceful fallback) ─────────────────────────────────────
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    SARIMAX_AVAILABLE = True
except ImportError:
    SARIMAX_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Data container for forecast output
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ForecastResult:
    """Standardized forecast output container."""
    model_name: str
    forecast: pd.Series               # predicted values, indexed by date
    lower_bound: pd.Series            # confidence interval lower
    upper_bound: pd.Series            # confidence interval upper
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def forecast_df(self) -> pd.DataFrame:
        """Return forecast as a tidy DataFrame."""
        return pd.DataFrame({
            "Date": self.forecast.index,
            "Forecast": self.forecast.values,
            "Lower_CI": self.lower_bound.values,
            "Upper_CI": self.upper_bound.values,
            "Model": self.model_name,
        })


# ─────────────────────────────────────────────────────────────────────────────
# 1. Moving Average (Baseline)
# ─────────────────────────────────────────────────────────────────────────────

class MovingAverageModel:
    """
    Simple Moving Average baseline model.
    Uses the last `window` observations to predict future demand.
    CI is computed from rolling std of the training series.
    """
    name = "Moving Average"

    def __init__(self, window: int = 7):
        self.window = window
        self._last_values: Optional[np.ndarray] = None
        self._std: float = 0.0

    def fit(self, series: pd.Series, **kwargs) -> "MovingAverageModel":
        self._last_values = series.values[-self.window:]
        self._std = series.rolling(self.window).std().dropna().mean()
        return self

    def predict(self, horizon: int, last_date: pd.Timestamp) -> ForecastResult:
        mean_val = float(np.mean(self._last_values))
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        forecast = pd.Series([mean_val] * horizon, index=future_dates)
        z = 1.96  # 95% CI
        lower = pd.Series([max(0, mean_val - z * self._std)] * horizon, index=future_dates)
        upper = pd.Series([mean_val + z * self._std] * horizon, index=future_dates)
        return ForecastResult(self.name, forecast, lower, upper)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Exponential Smoothing (Holt-Winters)
# ─────────────────────────────────────────────────────────────────────────────

class ExponentialSmoothingModel:
    """
    Triple Exponential Smoothing (Holt-Winters).
    Captures trend + multiplicative seasonality (weekly, period=7).
    CI estimated via residual std from in-sample fit.
    """
    name = "Exponential Smoothing"

    def __init__(self, seasonal_periods: int = 7):
        self.seasonal_periods = seasonal_periods
        self._model = None
        self._residual_std: float = 0.0

    def fit(self, series: pd.Series, **kwargs) -> "ExponentialSmoothingModel":
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels not installed.")
        # Use additive seasonality for stability
        self._model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=self.seasonal_periods,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        in_sample = self._model.fittedvalues
        self._residual_std = float(np.std(series.values - in_sample.values))
        return self

    def predict(self, horizon: int, last_date: pd.Timestamp) -> ForecastResult:
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        raw = self._model.forecast(horizon)
        forecast = pd.Series(raw.values, index=future_dates).clip(lower=0)

        # CI widens with forecast horizon (uncertainty accumulates)
        se = np.array([self._residual_std * np.sqrt(h) for h in range(1, horizon + 1)])
        z = 1.96
        lower = pd.Series((forecast.values - z * se).clip(min=0), index=future_dates)
        upper = pd.Series(forecast.values + z * se, index=future_dates)
        return ForecastResult(self.name, forecast, lower, upper)


# ─────────────────────────────────────────────────────────────────────────────
# 3. SARIMA
# ─────────────────────────────────────────────────────────────────────────────

class SARIMAModel:
    """
    Seasonal ARIMA (SARIMA) model via statsmodels.
    Order (1,1,1)(1,1,0,7) — weekly seasonal structure.
    CI obtained from model's built-in get_forecast().
    """
    name = "SARIMA"

    def __init__(self, order=(1,1,1), seasonal_order=(1,1,0,7)):
        self.order = order
        self.seasonal_order = seasonal_order
        self._result = None

    def fit(self, series: pd.Series, **kwargs) -> "SARIMAModel":
        if not SARIMAX_AVAILABLE:
            raise ImportError("statsmodels not installed.")
        model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._result = model.fit(disp=False, maxiter=200)
        return self

    def predict(self, horizon: int, last_date: pd.Timestamp) -> ForecastResult:
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        fc = self._result.get_forecast(steps=horizon)
        summary = fc.summary_frame(alpha=0.05)
        forecast = pd.Series(fc.predicted_mean.values, index=future_dates).clip(lower=0)
        lower   = pd.Series(summary["mean_ci_lower"].values.clip(min=0), index=future_dates)
        upper   = pd.Series(summary["mean_ci_upper"].values, index=future_dates)
        return ForecastResult(self.name, forecast, lower, upper)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Random Forest
# ─────────────────────────────────────────────────────────────────────────────

class RandomForestModel:
    """
    Random Forest Regressor for demand forecasting.
    Uses engineered lag/rolling features as inputs.
    CI estimated via percentiles of individual tree predictions.
    """
    name = "Random Forest"

    def __init__(self, n_estimators: int = 200, max_depth: int = 10, random_state: int = 42):
        self.rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        )
        self._feature_cols: list = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "RandomForestModel":
        self._feature_cols = list(X.columns)
        self.rf.fit(X, y)
        return self

    def predict_from_features(self, X_future: pd.DataFrame, future_dates: pd.DatetimeIndex) -> ForecastResult:
        """Predict directly from a pre-built future feature matrix."""
        tree_preds = np.array([t.predict(X_future[self._feature_cols]) for t in self.rf.estimators_])
        mean_pred = tree_preds.mean(axis=0).clip(min=0)
        lower_pred = np.percentile(tree_preds, 5, axis=0).clip(min=0)
        upper_pred = np.percentile(tree_preds, 95, axis=0)
        return ForecastResult(
            self.name,
            pd.Series(mean_pred, index=future_dates),
            pd.Series(lower_pred, index=future_dates),
            pd.Series(upper_pred, index=future_dates),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5. XGBoost
# ─────────────────────────────────────────────────────────────────────────────

class XGBoostModel:
    """
    XGBoost gradient boosting model for demand forecasting.
    CI computed via quantile regression using two auxiliary models (q=0.05, q=0.95).
    """
    name = "XGBoost"

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05,
                 max_depth: int = 6, random_state: int = 42):
        if not XGB_AVAILABLE:
            raise ImportError("xgboost not installed.")
        params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )
        self.model_mean  = xgb.XGBRegressor(**params)
        self.model_lower = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.05, **params)
        self.model_upper = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.95, **params)
        self._feature_cols: list = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "XGBoostModel":
        self._feature_cols = list(X.columns)
        self.model_mean.fit(X, y)
        try:
            self.model_lower.fit(X, y)
            self.model_upper.fit(X, y)
        except Exception:
            # Fall back if quantile objective not supported in this version
            self.model_lower = None
            self.model_upper = None
        return self

    def predict_from_features(self, X_future: pd.DataFrame, future_dates: pd.DatetimeIndex) -> ForecastResult:
        Xf = X_future[self._feature_cols]
        mean_pred = self.model_mean.predict(Xf).clip(min=0)
        if self.model_lower and self.model_upper:
            lower_pred = self.model_lower.predict(Xf).clip(min=0)
            upper_pred = self.model_upper.predict(Xf)
        else:
            residual_std = np.std(mean_pred) * 0.2
            lower_pred = (mean_pred - 1.96 * residual_std).clip(min=0)
            upper_pred = mean_pred + 1.96 * residual_std
        return ForecastResult(
            self.name,
            pd.Series(mean_pred, index=future_dates),
            pd.Series(lower_pred, index=future_dates),
            pd.Series(upper_pred, index=future_dates),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 6. LightGBM
# ─────────────────────────────────────────────────────────────────────────────

class LightGBMModel:
    """
    LightGBM gradient boosting — faster than XGBoost on large datasets.
    CI via quantile regression (alpha=0.05 and 0.95).
    """
    name = "LightGBM"

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05,
                 num_leaves: int = 31, random_state: int = 42):
        if not LGB_AVAILABLE:
            raise ImportError("lightgbm not installed.")
        common = dict(
            n_estimators=n_estimators, learning_rate=learning_rate,
            num_leaves=num_leaves, subsample=0.8, colsample_bytree=0.8,
            random_state=random_state, n_jobs=-1, verbose=-1,
        )
        self.model_mean  = lgb.LGBMRegressor(**common)
        self.model_lower = lgb.LGBMRegressor(objective="quantile", alpha=0.05, **common)
        self.model_upper = lgb.LGBMRegressor(objective="quantile", alpha=0.95, **common)
        self._feature_cols: list = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "LightGBMModel":
        self._feature_cols = list(X.columns)
        self.model_mean.fit(X, y)
        self.model_lower.fit(X, y)
        self.model_upper.fit(X, y)
        return self

    def predict_from_features(self, X_future: pd.DataFrame, future_dates: pd.DatetimeIndex) -> ForecastResult:
        Xf = X_future[self._feature_cols]
        mean_pred  = self.model_mean.predict(Xf).clip(min=0)
        lower_pred = self.model_lower.predict(Xf).clip(min=0)
        upper_pred = self.model_upper.predict(Xf)
        return ForecastResult(
            self.name,
            pd.Series(mean_pred, index=future_dates),
            pd.Series(lower_pred, index=future_dates),
            pd.Series(upper_pred, index=future_dates),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7. Prophet
# ─────────────────────────────────────────────────────────────────────────────

class ProphetModel:
    """
    Facebook Prophet — handles multiple seasonalities, holidays, and trend changes.
    Best model for business time-series with irregular events.
    Provides native uncertainty intervals.
    """
    name = "Prophet"

    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = True,
                 changepoint_prior_scale: float = 0.05):
        if not PROPHET_AVAILABLE:
            raise ImportError("prophet not installed.")
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self._model: Optional[Prophet] = None

    def fit(self, series: pd.Series, regressors: Optional[pd.DataFrame] = None, **kwargs) -> "ProphetModel":
        # Prophet requires columns: ds (date), y (value)
        train_df = pd.DataFrame({"ds": series.index, "y": series.values})

        self._model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=False,
            changepoint_prior_scale=self.changepoint_prior_scale,
            interval_width=0.95,
        )

        if regressors is not None:
            for col in regressors.columns:
                self._model.add_regressor(col)
            train_df = pd.concat([train_df, regressors.reset_index(drop=True)], axis=1)

        self._model.fit(train_df)
        self._regressors = regressors
        return self

    def predict(self, horizon: int, last_date: pd.Timestamp, future_regressors: Optional[pd.DataFrame] = None) -> ForecastResult:
        future_df = self._model.make_future_dataframe(periods=horizon, freq="D")
        future_only = future_df.tail(horizon).copy()

        if future_regressors is not None:
            for col in future_regressors.columns:
                future_only[col] = future_regressors[col].values[:horizon] if len(future_regressors) >= horizon \
                    else np.full(horizon, future_regressors[col].mean())

        result = self._model.predict(future_only)
        future_dates = pd.DatetimeIndex(result["ds"].values)
        forecast = pd.Series(result["yhat"].values.clip(min=0), index=future_dates)
        lower    = pd.Series(result["yhat_lower"].values.clip(min=0), index=future_dates)
        upper    = pd.Series(result["yhat_upper"].values, index=future_dates)
        return ForecastResult(self.name, forecast, lower, upper)


# ─────────────────────────────────────────────────────────────────────────────
# Model Persistence Utilities
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    """Serialize any model object to disk via pickle."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved → {path}")


def load_model(path: str):
    """Deserialize a pickled model from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Registry — discover available models
# ─────────────────────────────────────────────────────────────────────────────

def get_available_models() -> Dict[str, bool]:
    """Return a dict of model_name → is_available."""
    return {
        "Moving Average": True,
        "Exponential Smoothing": STATSMODELS_AVAILABLE,
        "SARIMA": SARIMAX_AVAILABLE,
        "Random Forest": True,
        "XGBoost": XGB_AVAILABLE,
        "LightGBM": LGB_AVAILABLE,
        "Prophet": PROPHET_AVAILABLE,
    }

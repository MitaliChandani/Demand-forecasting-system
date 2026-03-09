"""
evaluator.py
------------
Model evaluation metrics and comparison utilities.

Metrics implemented:
- MAE  : Mean Absolute Error
- RMSE : Root Mean Squared Error
- MAPE : Mean Absolute Percentage Error
- sMAPE: Symmetric MAPE
- R²   : Coefficient of Determination
- MASE : Mean Absolute Scaled Error (vs naive forecast)

Author: Demand Forecasting System
Purpose: B.Tech Major Project — model evaluation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from models.models import ForecastResult


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error — easy to interpret in original units."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error — penalises large errors more heavily."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error (%).
    epsilon prevents division by zero for zero actuals.
    """
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Symmetric MAPE (%) — bounded between 0% and 200%.
    More robust than MAPE for near-zero actuals.
    """
    num = np.abs(y_true - y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
    return float(np.mean(num / denom) * 100)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² — proportion of variance explained (1.0 = perfect)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-8))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """
    Mean Absolute Scaled Error.
    Scales MAE by the in-sample naive (lag-1) MAE.
    MASE < 1 → better than naive; MASE > 1 → worse than naive.
    """
    naive_mae = np.mean(np.abs(np.diff(y_train))) + 1e-8
    return mae(y_true, y_pred) / naive_mae


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics at once.

    Returns
    -------
    dict with keys: MAE, RMSE, MAPE, sMAPE, R2, MASE (if y_train provided)
    """
    metrics = {
        "MAE":   mae(y_true, y_pred),
        "RMSE":  rmse(y_true, y_pred),
        "MAPE":  mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "R²":    r_squared(y_true, y_pred),
    }
    if y_train is not None and len(y_train) > 1:
        metrics["MASE"] = mase(y_true, y_pred, y_train)
    return metrics


def compare_models(results: List[ForecastResult]) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a list of ForecastResults.
    Each result must have populated `metrics` dict.

    Returns
    -------
    pd.DataFrame sorted by RMSE ascending
    """
    rows = []
    for r in results:
        row = {"Model": r.model_name}
        row.update(r.metrics)
        rows.append(row)
    df = pd.DataFrame(rows)
    if "RMSE" in df.columns:
        df = df.sort_values("RMSE").reset_index(drop=True)
    return df


def cross_validate_timeseries(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    is_ml_model: bool = True,
) -> Dict[str, float]:
    """
    Walk-forward (expanding window) cross-validation for time-series.

    Parameters
    ----------
    model : sklearn-compatible model with .fit() and .predict()
    X     : Feature matrix (time-ordered)
    y     : Target series (time-ordered)
    n_splits : Number of CV folds
    is_ml_model : If True, uses sklearn API. If False, expects series-based fit.

    Returns
    -------
    dict with mean CV metrics
    """
    from sklearn.model_selection import TimeSeriesSplit

    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_metrics = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        if is_ml_model:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            continue  # statistical models handled separately

        m = compute_all_metrics(y_test.values, y_pred, y_train.values)
        all_metrics.append(m)

    if not all_metrics:
        return {}

    # Average across folds
    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    return avg

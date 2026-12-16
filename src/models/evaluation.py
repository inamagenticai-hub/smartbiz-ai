"""
SmartBiz AI - Evaluation metrics for demand forecasting.

All models in this project are judged with the same function,
calculate_metrics(), so comparisons are fair.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true, y_pred):
    """MAPE in percent. Days with zero actual sales are excluded (cannot divide by 0)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def wape(y_true, y_pred):
    """Weighted absolute percentage error: total error / total actual sales (percent)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    total = y_true.sum()
    if total <= 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / total * 100)


def calculate_metrics(y_true, y_pred):
    """Return a dictionary with all evaluation metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot calculate metrics on empty data.")

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": safe_mape(y_true, y_pred),
        "WAPE_%": wape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
    }
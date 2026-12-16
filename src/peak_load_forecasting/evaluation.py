from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > np.finfo(float).eps
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def regression_metrics_mw(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate only after predictions have been inverse-transformed to MW."""

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MSE_MW2": mse,
        "RMSE_MW": float(np.sqrt(mse)),
        "MAE_MW": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_pct": safe_mape_percent(y_true, y_pred),
    }

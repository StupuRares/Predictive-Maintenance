from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RiskConfig:
    # Risk score = 0.5*P(WARNING) + 1.0*P(FAILURE)
    warning_weight: float = 0.5
    failure_weight: float = 1.0

    # Action thresholds
    t_inspection: float = 0.30
    t_plan_stop: float = 0.60

    # Trend settings
    trend_window: int = 12  # last 12 predictions (~1h if step=5 min)
    accel_slope_threshold: float = 0.015  # risk increase per step


def compute_risk_score(probs: np.ndarray, cfg: RiskConfig) -> np.ndarray:
    """
    probs shape: (N, 3) -> [P0, P1, P2]
    returns risk_score in [0, 1]
    """
    p1 = probs[:, 1]
    p2 = probs[:, 2]
    risk = cfg.warning_weight * p1 + cfg.failure_weight * p2
    return np.clip(risk, 0.0, 1.0)


def recommend_action(risk_score: float, cfg: RiskConfig) -> str:
    if risk_score >= cfg.t_plan_stop:
        return "PLAN_STOP"
    if risk_score >= cfg.t_inspection:
        return "SCHEDULE_INSPECTION"
    return "NORMAL_OPERATION"


def rolling_slope(values: np.ndarray) -> np.ndarray:
    """
    Simple slope per step using least squares on rolling window.
    Returns array of slopes (NaN for early points).
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        start = 0
        # caller will slice window; we keep this function generic
    return out


def compute_trend_slope(risk_series: np.ndarray, window: int) -> np.ndarray:
    """
    For each time i, compute slope on last `window` points.
    """
    n = len(risk_series)
    slopes = np.full(n, np.nan, dtype=float)
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return slopes

    for i in range(window - 1, n):
        y = risk_series[i - window + 1 : i + 1].astype(float)
        y_mean = y.mean()
        slopes[i] = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    return slopes


def trend_alert(risk_score: float, slope: float, cfg: RiskConfig) -> str:
    """
    Extra industrial touch: if risk is growing fast, escalate.
    """
    if np.isnan(slope):
        return "NO_TREND_INFO"
    if slope >= cfg.accel_slope_threshold and risk_score >= cfg.t_inspection:
        return "ACCELERATING_RISK"
    return "STABLE_RISK"

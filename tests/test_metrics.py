"""Тесты расчёта метрик качества и доверительных интервалов."""

from __future__ import annotations

import numpy as np
import pytest

from power_forecast.config import ThresholdConfig
from power_forecast.models.metrics import (
    apply_prediction_interval,
    compute_mae,
    compute_mape,
    evaluate_daily_forecasts,
    fit_residual_quantiles,
)


def test_compute_mape_and_mae() -> None:
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([98.0, 204.0])
    assert compute_mape(y_true, y_pred) == pytest.approx(2.0)
    assert compute_mae(y_true, y_pred) == pytest.approx(3.0)


def test_evaluate_daily_forecasts_thresholds() -> None:
    y_true = np.full((10, 4), 50.0)
    y_pred = np.full((10, 4), 51.0)  # 2% MAPE
    metrics = evaluate_daily_forecasts(y_true, y_pred, ThresholdConfig())
    assert metrics.mape_mean_pct == pytest.approx(2.0)
    assert metrics.passes_mean_threshold is True
    assert metrics.passes_daily_threshold is True
    assert metrics.n_days == 10


def test_evaluate_daily_forecasts_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="2D-массивы"):
        evaluate_daily_forecasts(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


def test_prediction_interval_bounds_order() -> None:
    rng = np.random.default_rng(0)
    y_val_true = np.full((50, 6), 45.0)
    y_val_pred = y_val_true + rng.normal(0.0, 1.0, size=(50, 6))
    q_low, q_high = fit_residual_quantiles(y_val_true, y_val_pred, alpha=0.10)
    low, high = apply_prediction_interval(np.full((3, 6), 45.0), q_low, q_high)
    assert low.shape == (3, 6)
    assert (high > low).all()

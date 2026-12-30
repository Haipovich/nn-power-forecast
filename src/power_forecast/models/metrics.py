"""Модуль расчёта метрик качества прогноза и доверительных интервалов."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt

from power_forecast.config import ThresholdConfig

FloatArray = npt.NDArray[np.float64]


def compute_mape(y_true: npt.ArrayLike, y_pred: npt.ArrayLike, eps: float = 1e-6) -> float:
    """Вычисляет среднюю абсолютную процентную ошибку (MAPE, в процентах)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = np.maximum(np.abs(yt), eps)
    return float(np.mean(np.abs(yt - yp) / denom) * 100.0)


def compute_mae(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Вычисляет среднюю абсолютную ошибку (MAE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


@dataclass(frozen=True)
class ForecastMetrics:
    """Сводка метрик почасового суточного прогноза."""

    mape_mean_pct: float
    mae: float
    daily_mape_median_pct: float
    daily_mape_p95_pct: float
    daily_pass_rate: float
    passes_mean_threshold: bool
    passes_daily_threshold: bool
    n_days: int

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def evaluate_daily_forecasts(
    y_true_2d: npt.ArrayLike,
    y_pred_2d: npt.ArrayLike,
    thresholds: ThresholdConfig | None = None,
) -> ForecastMetrics:
    """Оценивает суточные прогнозы формы ``(n_days, horizon)`` по метрикам ТЗ."""
    cfg = thresholds or ThresholdConfig()
    yt = np.asarray(y_true_2d, dtype=np.float64)
    yp = np.asarray(y_pred_2d, dtype=np.float64)
    if yt.ndim != 2 or yp.shape != yt.shape:
        raise ValueError(f"Ожидались 2D-массивы одинаковой формы, получено {yt.shape} и {yp.shape}")

    daily_mapes = np.array([compute_mape(yt[i], yp[i]) for i in range(yt.shape[0])])
    mape_mean = compute_mape(yt, yp)
    mae = compute_mae(yt, yp)
    pass_rate = float(np.mean(daily_mapes <= cfg.mape_daily_pct))

    return ForecastMetrics(
        mape_mean_pct=round(mape_mean, 4),
        mae=round(mae, 4),
        daily_mape_median_pct=round(float(np.median(daily_mapes)), 4),
        daily_mape_p95_pct=round(float(np.percentile(daily_mapes, 95)), 4),
        daily_pass_rate=round(pass_rate, 4),
        passes_mean_threshold=bool(mape_mean <= cfg.mape_mean_pct),
        passes_daily_threshold=bool(pass_rate >= cfg.daily_pass_rate),
        n_days=int(yt.shape[0]),
    )


def fit_residual_quantiles(
    y_val_true_2d: npt.ArrayLike,
    y_val_pred_2d: npt.ArrayLike,
    alpha: float = 0.10,
) -> tuple[FloatArray, FloatArray]:
    """Оценивает эмпирические квантили остатков на валидации для каждого часа горизонта."""
    residuals = np.asarray(y_val_true_2d, dtype=np.float64) - np.asarray(
        y_val_pred_2d, dtype=np.float64
    )
    q_low = np.quantile(residuals, alpha / 2.0, axis=0)
    q_high = np.quantile(residuals, 1.0 - alpha / 2.0, axis=0)
    return q_low.astype(np.float64), q_high.astype(np.float64)


def apply_prediction_interval(
    y_pred_2d: npt.ArrayLike,
    q_low: FloatArray,
    q_high: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Накладывает калиброванные границы доверительного интервала на прогноз."""
    yp = np.asarray(y_pred_2d, dtype=np.float64)
    lower = yp + q_low[None, :]
    upper = yp + q_high[None, :]
    return lower.astype(np.float64), upper.astype(np.float64)

"""Общие синтетические фикстуры для автономного запуска тестов (без data/raw/)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from power_forecast.config import ModelConfig, SplitConfig


@pytest.fixture
def synthetic_station_df() -> pd.DataFrame:
    """Генерирует 400 часов реалистичной синтетической телеметрии КС."""
    rng = np.random.default_rng(42)
    index = pd.date_range("2023-10-20 00:00:00", periods=400, freq="h")
    t = np.arange(400, dtype=np.float32)
    p_in = 40.0 + 1.5 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.15, size=400)
    p_out = 48.0 + 2.0 * np.sin(2.0 * np.pi * t / 24.0 + 0.3) + rng.normal(0.0, 0.2, size=400)
    return pd.DataFrame(
        {
            "P_in": p_in.astype("float32"),
            "P_out": p_out.astype("float32"),
            "T_in": (10.0 + rng.normal(0.0, 1.0, size=400)).astype("float32"),
            "Tnv": (-5.0 + 3.0 * np.sin(2.0 * np.pi * t / 48.0)).astype("float32"),
            "GPAinwork": rng.integers(1, 3, size=400).astype("float32"),
        },
        index=index,
    )


@pytest.fixture
def compact_model_cfg() -> ModelConfig:
    """Ускоренная конфигурация окна и обучения для юнит-тестов."""
    return ModelConfig(
        horizon=6,
        seq_len=24,
        lags=(1, 2, 4, 24),
        rolling_windows=(12, 24),
        top_k_grs=2,
        max_weather_stations=1,
        train_stride_hours=2,
        gru_epochs=3,
        gru_patience=2,
        gru_batch_size=16,
    )


@pytest.fixture
def compact_split_cfg() -> SplitConfig:
    """Короткий хронологический split, попадающий в 400-часовой синтетический ряд."""
    return SplitConfig(
        train_end="2023-10-30 23:00:00",
        val_start="2023-10-31 00:00:00",
        val_end="2023-11-02 23:00:00",
        test_start="2023-11-03 00:00:00",
        test_end="2023-11-05 15:00:00",
    )

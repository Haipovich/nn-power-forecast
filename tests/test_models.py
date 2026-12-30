"""Smoke-тесты обучения, сохранения и загрузки LightGBM и PyTorch GRU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from power_forecast.config import ModelConfig, SplitConfig
from power_forecast.data.features import build_sequence_splits, build_tabular_splits
from power_forecast.models.lgbm_model import LGBMForecaster
from power_forecast.models.rnn_model import GRUForecaster


def test_lgbm_fit_predict_save_load(
    synthetic_station_df: pd.DataFrame,
    compact_split_cfg: SplitConfig,
    compact_model_cfg: ModelConfig,
    tmp_path: Path,
) -> None:
    tr, va, te = build_tabular_splits(synthetic_station_df, compact_split_cfg, compact_model_cfg)
    model = LGBMForecaster(params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5})
    info = model.fit(tr, va)
    assert info.best_iter_pin >= 1
    pin_pred, pout_pred = model.predict_2d(te, compact_model_cfg.horizon)
    assert pin_pred.shape == (len(te.origins), compact_model_cfg.horizon)
    assert pout_pred.shape == (len(te.origins), compact_model_cfg.horizon)
    assert np.isfinite(pin_pred).all()

    save_path = tmp_path / "lgbm.joblib"
    model.save(save_path)
    loaded = LGBMForecaster.load(save_path)
    pin_loaded, _ = loaded.predict_2d(te, compact_model_cfg.horizon)
    assert np.allclose(pin_pred, pin_loaded)


def test_gru_fit_predict_save_load(
    synthetic_station_df: pd.DataFrame,
    compact_split_cfg: SplitConfig,
    compact_model_cfg: ModelConfig,
    tmp_path: Path,
) -> None:
    tr, va, te, _ = build_sequence_splits(
        synthetic_station_df, compact_split_cfg, compact_model_cfg
    )
    model = GRUForecaster(
        input_size=tr.x.shape[2],
        horizon=compact_model_cfg.horizon,
        hidden_size=16,
        num_layers=1,
        batch_size=16,
        epochs=2,
        patience=2,
        device="cpu",
    )
    info = model.fit(tr, va)
    assert info.epochs_ran >= 1
    pin_pred, pout_pred = model.predict_2d(te)
    assert pin_pred.shape == (len(te.origins), compact_model_cfg.horizon)
    assert pout_pred.shape == (len(te.origins), compact_model_cfg.horizon)
    assert np.isfinite(pin_pred).all()

    save_path = tmp_path / "gru.pt"
    model.save(save_path)
    loaded = GRUForecaster.load(save_path, device="cpu")
    pin_loaded, _ = loaded.predict_2d(te)
    assert np.allclose(pin_pred, pin_loaded, atol=1e-5)

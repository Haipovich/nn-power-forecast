"""Тесты генерации признаков и отсутствия утечек из будущего."""

from __future__ import annotations

import numpy as np
import pandas as pd

from power_forecast.config import ModelConfig, SplitConfig
from power_forecast.data.features import (
    build_origin_features,
    build_sequence_splits,
    build_tabular_splits,
)


def test_build_origin_features_no_future_leakage(
    synthetic_station_df: pd.DataFrame,
    compact_model_cfg: ModelConfig,
) -> None:
    df_a = synthetic_station_df.copy()
    df_b = synthetic_station_df.copy()
    cutoff = 200
    # Изменяем будущее строго начиная с cutoff (момента старта прогноза t0).
    df_b.iloc[cutoff:, df_b.columns.get_loc("P_in")] = 999.0
    df_b.iloc[cutoff:, df_b.columns.get_loc("Tnv")] = 999.0

    feats_a = build_origin_features(df_a, compact_model_cfg)
    feats_b = build_origin_features(df_b, compact_model_cfg)

    pd.testing.assert_series_equal(feats_a.iloc[cutoff], feats_b.iloc[cutoff])


def test_tabular_and_sequence_splits_shapes_and_chronology(
    synthetic_station_df: pd.DataFrame,
    compact_split_cfg: SplitConfig,
    compact_model_cfg: ModelConfig,
) -> None:
    tr_tab, va_tab, te_tab = build_tabular_splits(
        synthetic_station_df, compact_split_cfg, compact_model_cfg
    )
    assert len(tr_tab.x) == len(tr_tab.origins) * compact_model_cfg.horizon
    assert len(va_tab.x) == len(va_tab.origins) * compact_model_cfg.horizon
    assert len(te_tab.x) == len(te_tab.origins) * compact_model_cfg.horizon
    assert tr_tab.origins.max() < va_tab.origins.min()
    assert va_tab.origins.max() < te_tab.origins.min()
    assert np.allclose(tr_tab.y_pin_true - tr_tab.last_pin, tr_tab.y_pin_delta)

    tr_seq, va_seq, te_seq, scaler = build_sequence_splits(
        synthetic_station_df, compact_split_cfg, compact_model_cfg
    )
    assert tr_seq.x.shape[1] == compact_model_cfg.seq_len
    assert tr_seq.y_delta.shape[1] == compact_model_cfg.horizon
    assert tr_seq.y_delta.shape[2] == 2
    assert va_seq.origins.max() < te_seq.origins.min()
    assert scaler.mean_ is not None

"""Генерация признаков без утечек из будущего для табличных моделей и RNN."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.preprocessing import StandardScaler

from power_forecast.config import ModelConfig, SplitConfig

FloatArray = npt.NDArray[np.float32]


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Циклические календарные признаки для заданных меток времени."""
    hour = index.hour.to_numpy(dtype=np.float32)
    dow = index.day_of_week.to_numpy(dtype=np.float32)
    month = index.month.to_numpy(dtype=np.float32)
    cal_df: pd.DataFrame = pd.DataFrame(
        {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "month_sin": np.sin(2.0 * np.pi * (month - 1.0) / 12.0),
            "month_cos": np.cos(2.0 * np.pi * (month - 1.0) / 12.0),
            "is_weekend": (dow >= 5).astype(np.float32),
        },
        index=index,
        dtype="float32",
    )
    return cal_df


def build_origin_features(df: pd.DataFrame, model_cfg: ModelConfig) -> pd.DataFrame:
    """Строит признаки на момент старта прогноза t0 с использованием данных <= t0 - 1ч.

    Каждая строка с индексом ``t0`` описывает только прошлую информацию, доступную
    перед прогнозированием окна ``[t0, t0 + horizon - 1]``.
    """
    features: dict[str, pd.Series[float]] = {}

    # Лаги, разности и скользящие статистики целевых давлений.
    for target in ("P_in", "P_out"):
        s = df[target].astype("float32")
        for lag in model_cfg.lags:
            features[f"{target}_lag_{lag}"] = s.shift(lag)
        features[f"{target}_diff_1_24"] = s.shift(1) - s.shift(25)
        features[f"{target}_diff_1_168"] = s.shift(1) - s.shift(169)
        past = s.shift(1)
        for win in model_cfg.rolling_windows:
            roll = past.rolling(win, min_periods=max(1, win // 4))
            features[f"{target}_roll_mean_{win}"] = roll.mean()
            features[f"{target}_roll_std_{win}"] = roll.std().fillna(0.0)
            features[f"{target}_roll_min_{win}"] = roll.min()
            features[f"{target}_roll_max_{win}"] = roll.max()

    # Экзогенные признаки — строго сдвиг на 1 час назад (известны до t0).
    exo_cols = [c for c in df.columns if c not in ("P_in", "P_out")]
    for col in exo_cols:
        features[f"exo_{col}_lag1"] = df[col].shift(1).astype("float32")

    out: pd.DataFrame = pd.DataFrame(features, index=df.index).astype("float32")
    return out


def _select_origins(
    index: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: int,
    min_history: int,
    stride: int,
    midnight_only: bool = False,
) -> list[int]:
    """Возвращает позиционные индексы допустимых моментов старта прогноза."""
    n = len(index)
    selected: list[int] = []
    for pos in range(min_history, n - horizon + 1):
        ts = index[pos]
        if ts < start or ts > end:
            continue
        if midnight_only and ts.hour != 0:
            continue
        selected.append(pos)
    if not midnight_only and stride > 1:
        selected = selected[::stride]
    return selected


@dataclass
class TabularSplit:
    """Готовая табличная выборка для обучения и оценки LightGBM."""

    x: pd.DataFrame
    y_pin_delta: FloatArray
    y_pout_delta: FloatArray
    y_pin_true: FloatArray
    y_pout_true: FloatArray
    last_pin: FloatArray
    last_pout: FloatArray
    origins: pd.DatetimeIndex
    target_times: pd.DatetimeIndex
    horizons: npt.NDArray[np.int32]


def _build_tabular_for_origins(
    df: pd.DataFrame,
    origin_feats: pd.DataFrame,
    cal_feats: pd.DataFrame,
    origin_positions: list[int],
    horizon: int,
) -> TabularSplit:
    """Разворачивает окна (t0, h=1..horizon) в плоскую таблицу."""
    n_origins = len(origin_positions)
    h_idx = np.arange(horizon, dtype=np.int32)
    pos_arr = np.asarray(origin_positions, dtype=np.int32)

    # Повторяем каждую строку признаков t0 на все часы горизонта.
    origin_matrix = origin_feats.to_numpy(dtype=np.float32)[pos_arr]
    repeated_origin = np.repeat(origin_matrix, horizon, axis=0)

    target_pos = (pos_arr[:, None] + h_idx[None, :]).reshape(-1)
    cal_matrix = cal_feats.to_numpy(dtype=np.float32)[target_pos]
    horizons = np.tile(h_idx + 1, n_origins).astype(np.int32)

    p_in_vals = df["P_in"].to_numpy(dtype=np.float32)
    p_out_vals = df["P_out"].to_numpy(dtype=np.float32)

    last_pin_origin = p_in_vals[pos_arr - 1]
    last_pout_origin = p_out_vals[pos_arr - 1]
    last_pin = np.repeat(last_pin_origin, horizon)
    last_pout = np.repeat(last_pout_origin, horizon)

    y_pin_true = p_in_vals[target_pos]
    y_pout_true = p_out_vals[target_pos]
    y_pin_delta = y_pin_true - last_pin
    y_pout_delta = y_pout_true - last_pout

    cols = list(origin_feats.columns) + list(cal_feats.columns) + ["horizon"]
    x_mat = np.column_stack([repeated_origin, cal_matrix, horizons.astype(np.float32)])
    x_df = pd.DataFrame(x_mat, columns=cols, dtype="float32")

    return TabularSplit(
        x=x_df,
        y_pin_delta=y_pin_delta.astype(np.float32),
        y_pout_delta=y_pout_delta.astype(np.float32),
        y_pin_true=y_pin_true.astype(np.float32),
        y_pout_true=y_pout_true.astype(np.float32),
        last_pin=last_pin.astype(np.float32),
        last_pout=last_pout.astype(np.float32),
        origins=df.index[pos_arr],
        target_times=df.index[target_pos],
        horizons=horizons,
    )


def build_tabular_splits(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
    model_cfg: ModelConfig,
) -> tuple[TabularSplit, TabularSplit, TabularSplit]:
    """Строит (train, val, test) табличные выборки для LightGBM без утечек."""
    dt_index = pd.DatetimeIndex(df.index)
    origin_feats = build_origin_features(df, model_cfg)
    cal_feats = _calendar_features(dt_index)
    min_history = max(*model_cfg.lags, *model_cfg.rolling_windows) + 1

    train_pos = _select_origins(
        dt_index,
        start=dt_index.min(),
        end=pd.Timestamp(split_cfg.train_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=model_cfg.train_stride_hours,
        midnight_only=False,
    )
    val_pos = _select_origins(
        dt_index,
        start=pd.Timestamp(split_cfg.val_start),
        end=pd.Timestamp(split_cfg.val_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=1,
        midnight_only=True,
    )
    test_pos = _select_origins(
        dt_index,
        start=pd.Timestamp(split_cfg.test_start),
        end=pd.Timestamp(split_cfg.test_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=1,
        midnight_only=True,
    )

    return (
        _build_tabular_for_origins(df, origin_feats, cal_feats, train_pos, model_cfg.horizon),
        _build_tabular_for_origins(df, origin_feats, cal_feats, val_pos, model_cfg.horizon),
        _build_tabular_for_origins(df, origin_feats, cal_feats, test_pos, model_cfg.horizon),
    )


@dataclass
class SequenceSplit:
    """Готовая тензорная выборка для PyTorch GRU."""

    x: FloatArray  # (N, seq_len, n_features)
    y_delta: FloatArray  # (N, horizon, 2)
    y_true: FloatArray  # (N, horizon, 2)
    last_vals: FloatArray  # (N, 2)
    origins: pd.DatetimeIndex


def _build_sequence_for_origins(
    scaled_feats: FloatArray,
    targets_raw: FloatArray,
    index: pd.DatetimeIndex,
    origin_positions: list[int],
    seq_len: int,
    horizon: int,
) -> SequenceSplit:
    """Собирает окна (seq_len -> horizon) для рекуррентной сети."""
    n = len(origin_positions)
    n_feats = scaled_feats.shape[1]
    x = np.empty((n, seq_len, n_feats), dtype=np.float32)
    y_true = np.empty((n, horizon, 2), dtype=np.float32)
    last_vals = np.empty((n, 2), dtype=np.float32)

    for i, pos in enumerate(origin_positions):
        x[i] = scaled_feats[pos - seq_len : pos]
        y_true[i] = targets_raw[pos : pos + horizon]
        last_vals[i] = targets_raw[pos - 1]

    y_delta = y_true - last_vals[:, None, :]
    return SequenceSplit(
        x=x,
        y_delta=y_delta.astype(np.float32),
        y_true=y_true.astype(np.float32),
        last_vals=last_vals.astype(np.float32),
        origins=index[np.asarray(origin_positions, dtype=np.int32)],
    )


def build_sequence_splits(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
    model_cfg: ModelConfig,
) -> tuple[SequenceSplit, SequenceSplit, SequenceSplit, StandardScaler]:
    """Строит (train, val, test, scaler) для GRU. Скейлер обучается строго на train."""
    dt_index = pd.DatetimeIndex(df.index)
    cal_feats = _calendar_features(dt_index)
    full_feats = pd.concat([df, cal_feats], axis=1).astype("float32")
    raw_mat = full_feats.to_numpy(dtype=np.float32)
    targets_raw = df[["P_in", "P_out"]].to_numpy(dtype=np.float32)

    train_mask = np.asarray(dt_index <= pd.Timestamp(split_cfg.train_end), dtype=bool)
    scaler = StandardScaler()
    scaler.fit(raw_mat[train_mask])
    scaled_mat = scaler.transform(raw_mat).astype(np.float32)
    scaled_mat = np.nan_to_num(scaled_mat, nan=0.0, posinf=0.0, neginf=0.0)

    min_history = model_cfg.seq_len
    train_pos = _select_origins(
        dt_index,
        start=dt_index.min(),
        end=pd.Timestamp(split_cfg.train_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=model_cfg.train_stride_hours,
        midnight_only=False,
    )
    val_pos = _select_origins(
        dt_index,
        start=pd.Timestamp(split_cfg.val_start),
        end=pd.Timestamp(split_cfg.val_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=1,
        midnight_only=True,
    )
    test_pos = _select_origins(
        dt_index,
        start=pd.Timestamp(split_cfg.test_start),
        end=pd.Timestamp(split_cfg.test_end) - pd.Timedelta(hours=model_cfg.horizon - 1),
        horizon=model_cfg.horizon,
        min_history=min_history,
        stride=1,
        midnight_only=True,
    )

    return (
        _build_sequence_for_origins(
            scaled_mat, targets_raw, dt_index, train_pos, model_cfg.seq_len, model_cfg.horizon
        ),
        _build_sequence_for_origins(
            scaled_mat, targets_raw, dt_index, val_pos, model_cfg.seq_len, model_cfg.horizon
        ),
        _build_sequence_for_origins(
            scaled_mat, targets_raw, dt_index, test_pos, model_cfg.seq_len, model_cfg.horizon
        ),
        scaler,
    )

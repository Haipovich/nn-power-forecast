"""Пайплайн обучения, перебора гиперпараметров и сохранения артефактов."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from power_forecast.config import ProjectConfig
from power_forecast.data.features import (
    SequenceSplit,
    TabularSplit,
    build_sequence_splits,
    build_tabular_splits,
)
from power_forecast.data.loader import build_station_dataset, load_autoplan_pressure
from power_forecast.models.lgbm_model import LGBMForecaster
from power_forecast.models.metrics import (
    ForecastMetrics,
    apply_prediction_interval,
    evaluate_daily_forecasts,
    fit_residual_quantiles,
)
from power_forecast.models.rnn_model import GRUForecaster


def _get_versions() -> list[dict[str, str]]:
    """Собирает фактические версии библиотек пайплайна для отчёта."""
    libs = [
        ("Python", "runtime", platform.python_version()),
        ("Табличные данные", "pandas", ""),
        ("Массивы", "numpy", ""),
        ("Чтение Excel", "openpyxl", ""),
        ("Parquet", "pyarrow", ""),
        ("Скейлер / метрики", "scikit-learn", ""),
        ("Градиентный бустинг", "lightgbm", ""),
        ("Нейросеть (GRU)", "torch", ""),
        ("Конфигурация", "pydantic", ""),
        ("Веб-интерфейс", "streamlit", ""),
        ("Графики", "plotly", ""),
        ("Сериализация", "joblib", ""),
    ]
    rows: list[dict[str, str]] = []
    for role, pkg, fixed_ver in libs:
        if fixed_ver:
            ver = fixed_ver
        else:
            try:
                ver = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                ver = "not-installed"
        rows.append({"component": role, "library": pkg, "version": ver})
    return rows


def _hardware_info() -> dict[str, Any]:
    """Фиксирует сведения о вычислительном оборудовании."""
    gpu_name: str | None = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
    }


def _eval_split_pair(
    y_pin_true: np.ndarray,
    y_pout_true: np.ndarray,
    y_pin_pred: np.ndarray,
    y_pout_pred: np.ndarray,
    config: ProjectConfig,
) -> dict[str, dict[str, float | int | bool]]:
    m_in: ForecastMetrics = evaluate_daily_forecasts(y_pin_true, y_pin_pred, config.thresholds)
    m_out: ForecastMetrics = evaluate_daily_forecasts(y_pout_true, y_pout_pred, config.thresholds)
    return {"P_in": m_in.to_dict(), "P_out": m_out.to_dict()}


def _build_plan_arrays(
    plan_df: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Формирует 2D-массивы исторического плана P_Plan для тех же суток и горизонтов."""
    if plan_df.empty:
        return None
    p_in_rows: list[np.ndarray] = []
    p_out_rows: list[np.ndarray] = []
    for origin in origins:
        idx = pd.date_range(origin, periods=horizon, freq="h")
        sub = plan_df.reindex(idx)
        if sub["P_in_plan"].isna().any() or sub["P_out_plan"].isna().any():
            return None
        p_in_rows.append(sub["P_in_plan"].to_numpy(dtype=np.float32))
        p_out_rows.append(sub["P_out_plan"].to_numpy(dtype=np.float32))
    return np.vstack(p_in_rows), np.vstack(p_out_rows)


def _train_lgbm_with_tuning(
    train_tab: TabularSplit,
    val_tab: TabularSplit,
    horizon: int,
    seed: int,
) -> tuple[LGBMForecaster, list[dict[str, Any]]]:
    """Перебирает компактную сетку гиперпараметров LightGBM по валидационному MAPE."""
    grid: list[dict[str, Any]] = [
        {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40},
        {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 40},
        {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 60},
    ]
    y_val_in = val_tab.y_pin_true.reshape(-1, horizon)
    y_val_out = val_tab.y_pout_true.reshape(-1, horizon)

    best_score = float("inf")
    best_model: LGBMForecaster | None = None
    history: list[dict[str, Any]] = []

    for params in grid:
        model = LGBMForecaster(params=params, random_seed=seed)
        info = model.fit(train_tab, val_tab)
        pred_in, pred_out = model.predict_2d(val_tab, horizon)
        m_in = evaluate_daily_forecasts(y_val_in, pred_in)
        m_out = evaluate_daily_forecasts(y_val_out, pred_out)
        avg_mape = 0.5 * (m_in.mape_mean_pct + m_out.mape_mean_pct)
        history.append(
            {
                "params": params,
                "val_mape_pin": m_in.mape_mean_pct,
                "val_mape_pout": m_out.mape_mean_pct,
                "val_mape_avg": round(avg_mape, 4),
                "best_iter_pin": info.best_iter_pin,
                "best_iter_pout": info.best_iter_pout,
                "train_seconds": info.train_seconds,
            }
        )
        if avg_mape < best_score:
            best_score = avg_mape
            best_model = model

    assert best_model is not None
    return best_model, history


def _train_gru_with_tuning(
    train_seq: SequenceSplit,
    val_seq: SequenceSplit,
    config: ProjectConfig,
) -> tuple[GRUForecaster, list[dict[str, Any]]]:
    """Перебирает компактную сетку гиперпараметров PyTorch GRU по валидационному MAPE."""
    grid: list[dict[str, Any]] = [
        {"hidden_size": 64, "lr": 1e-3, "dropout": 0.2},
        {"hidden_size": 96, "lr": 7e-4, "dropout": 0.25},
    ]
    input_size = train_seq.x.shape[2]
    best_score = float("inf")
    best_model: GRUForecaster | None = None
    history: list[dict[str, Any]] = []

    for params in grid:
        model = GRUForecaster(
            input_size=input_size,
            horizon=config.model.horizon,
            hidden_size=int(params["hidden_size"]),
            lr=float(params["lr"]),
            dropout=float(params["dropout"]),
            batch_size=config.model.gru_batch_size,
            epochs=config.model.gru_epochs,
            patience=config.model.gru_patience,
            random_seed=config.model.random_seed,
        )
        info = model.fit(train_seq, val_seq)
        pred_in, pred_out = model.predict_2d(val_seq)
        m_in = evaluate_daily_forecasts(val_seq.y_true[:, :, 0], pred_in)
        m_out = evaluate_daily_forecasts(val_seq.y_true[:, :, 1], pred_out)
        avg_mape = 0.5 * (m_in.mape_mean_pct + m_out.mape_mean_pct)
        history.append(
            {
                "params": params,
                "val_mape_pin": m_in.mape_mean_pct,
                "val_mape_pout": m_out.mape_mean_pct,
                "val_mape_avg": round(avg_mape, 4),
                "epochs_ran": info.epochs_ran,
                "best_epoch": info.best_epoch,
                "best_val_loss": info.best_val_loss,
                "train_seconds": info.train_seconds,
                "device": info.device,
            }
        )
        if avg_mape < best_score:
            best_score = avg_mape
            best_model = model

    assert best_model is not None
    return best_model, history


def _assemble_prediction_rows(
    station: str,
    model_name: str,
    origins: pd.DatetimeIndex,
    horizon: int,
    y_pin_true: np.ndarray,
    y_pout_true: np.ndarray,
    y_pin_pred: np.ndarray,
    y_pout_pred: np.ndarray,
    pin_low: np.ndarray,
    pin_high: np.ndarray,
    pout_low: np.ndarray,
    pout_high: np.ndarray,
    plan_arrays: tuple[np.ndarray, np.ndarray] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for day_i, origin in enumerate(origins):
        date_str = origin.strftime("%Y-%m-%d")
        for h in range(horizon):
            ts = origin + pd.Timedelta(hours=h)
            row: dict[str, Any] = {
                "station": station,
                "model": model_name,
                "date": date_str,
                "DateTime": ts,
                "horizon": h + 1,
                "P_in_true": float(y_pin_true[day_i, h]),
                "P_in_pred": float(y_pin_pred[day_i, h]),
                "P_in_low": float(pin_low[day_i, h]),
                "P_in_high": float(pin_high[day_i, h]),
                "P_out_true": float(y_pout_true[day_i, h]),
                "P_out_pred": float(y_pout_pred[day_i, h]),
                "P_out_low": float(pout_low[day_i, h]),
                "P_out_high": float(pout_high[day_i, h]),
                "P_in_plan": float(plan_arrays[0][day_i, h]) if plan_arrays else np.nan,
                "P_out_plan": float(plan_arrays[1][day_i, h]) if plan_arrays else np.nan,
            }
            rows.append(row)
    return rows


def run_training(config: ProjectConfig | None = None, use_cache: bool = True) -> dict[str, Any]:
    """Полный цикл подготовки данных, обучения, оценки и сохранения артефактов."""
    cfg = config or ProjectConfig()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    horizon = cfg.model.horizon

    print(f"[1/4] Загрузка витрин данных для {len(cfg.stations)} КС...")
    datasets: dict[str, pd.DataFrame] = {}
    for station in cfg.stations:
        df = build_station_dataset(cfg, station, use_cache=use_cache)
        datasets[station] = df
        print(f"  - {station}: shape={df.shape}, period={df.index.min()} .. {df.index.max()}")

    plans_by_station, ap_mapping = load_autoplan_pressure(cfg.raw_data_dir, datasets)
    print(f"[2/4] Сопоставление Автоплан давление (Object -> КС): {ap_mapping}")

    all_pred_rows: list[dict[str, Any]] = []
    stations_report: dict[str, Any] = {}

    for station in cfg.stations:
        print(f"\n[3/4] Обучение моделей для {station}...")
        df = datasets[station]
        train_tab, val_tab, test_tab = build_tabular_splits(df, cfg.split, cfg.model)
        train_seq, val_seq, test_seq, _scaler = build_sequence_splits(df, cfg.split, cfg.model)

        y_train_in = train_tab.y_pin_true.reshape(-1, horizon)
        y_train_out = train_tab.y_pout_true.reshape(-1, horizon)
        y_val_in = val_tab.y_pin_true.reshape(-1, horizon)
        y_val_out = val_tab.y_pout_true.reshape(-1, horizon)
        y_test_in = test_tab.y_pin_true.reshape(-1, horizon)
        y_test_out = test_tab.y_pout_true.reshape(-1, horizon)

        # Baseline 1: Naive persistence (последнее известное давление до t0).
        naive_test_in = test_tab.last_pin.reshape(-1, horizon)
        naive_test_out = test_tab.last_pout.reshape(-1, horizon)
        naive_val_in = val_tab.last_pin.reshape(-1, horizon)
        naive_val_out = val_tab.last_pout.reshape(-1, horizon)
        naive_metrics_test = _eval_split_pair(
            y_test_in, y_test_out, naive_test_in, naive_test_out, cfg
        )
        naive_metrics_val = _eval_split_pair(y_val_in, y_val_out, naive_val_in, naive_val_out, cfg)

        # Baseline 2: Исторический план P_Plan (если найден Object).
        plan_test = _build_plan_arrays(plans_by_station[station], test_tab.origins, horizon)
        plan_metrics_test = (
            _eval_split_pair(y_test_in, y_test_out, plan_test[0], plan_test[1], cfg)
            if plan_test is not None
            else None
        )

        # Модель 1: LightGBM с перебором гиперпараметров.
        lgbm_model, lgbm_tuning = _train_lgbm_with_tuning(
            train_tab, val_tab, horizon, cfg.model.random_seed
        )
        lgbm_model.save(cfg.models_dir / f"{station}_lgbm.joblib")
        lgbm_train_in, lgbm_train_out = lgbm_model.predict_2d(train_tab, horizon)
        lgbm_val_in, lgbm_val_out = lgbm_model.predict_2d(val_tab, horizon)
        lgbm_test_in, lgbm_test_out = lgbm_model.predict_2d(test_tab, horizon)

        q_in_lo, q_in_hi = fit_residual_quantiles(y_val_in, lgbm_val_in, cfg.model.interval_alpha)
        q_out_lo, q_out_hi = fit_residual_quantiles(
            y_val_out, lgbm_val_out, cfg.model.interval_alpha
        )
        lgbm_in_lo, lgbm_in_hi = apply_prediction_interval(lgbm_test_in, q_in_lo, q_in_hi)
        lgbm_out_lo, lgbm_out_hi = apply_prediction_interval(lgbm_test_out, q_out_lo, q_out_hi)
        all_pred_rows.extend(
            _assemble_prediction_rows(
                station,
                "LightGBM",
                test_tab.origins,
                horizon,
                y_test_in,
                y_test_out,
                lgbm_test_in,
                lgbm_test_out,
                lgbm_in_lo,
                lgbm_in_hi,
                lgbm_out_lo,
                lgbm_out_hi,
                plan_test,
            )
        )

        lgbm_metrics = {
            "train": _eval_split_pair(y_train_in, y_train_out, lgbm_train_in, lgbm_train_out, cfg),
            "val": _eval_split_pair(y_val_in, y_val_out, lgbm_val_in, lgbm_val_out, cfg),
            "test": _eval_split_pair(y_test_in, y_test_out, lgbm_test_in, lgbm_test_out, cfg),
        }

        # Модель 2: PyTorch GRU с перебором гиперпараметров.
        gru_model, gru_tuning = _train_gru_with_tuning(train_seq, val_seq, cfg)
        gru_model.save(cfg.models_dir / f"{station}_gru.pt")
        gru_train_in, gru_train_out = gru_model.predict_2d(train_seq)
        gru_val_in, gru_val_out = gru_model.predict_2d(val_seq)
        gru_test_in, gru_test_out = gru_model.predict_2d(test_seq)

        gq_in_lo, gq_in_hi = fit_residual_quantiles(
            val_seq.y_true[:, :, 0], gru_val_in, cfg.model.interval_alpha
        )
        gq_out_lo, gq_out_hi = fit_residual_quantiles(
            val_seq.y_true[:, :, 1], gru_val_out, cfg.model.interval_alpha
        )
        gru_in_lo, gru_in_hi = apply_prediction_interval(gru_test_in, gq_in_lo, gq_in_hi)
        gru_out_lo, gru_out_hi = apply_prediction_interval(gru_test_out, gq_out_lo, gq_out_hi)
        all_pred_rows.extend(
            _assemble_prediction_rows(
                station,
                "PyTorch GRU",
                test_seq.origins,
                horizon,
                test_seq.y_true[:, :, 0],
                test_seq.y_true[:, :, 1],
                gru_test_in,
                gru_test_out,
                gru_in_lo,
                gru_in_hi,
                gru_out_lo,
                gru_out_hi,
                plan_test,
            )
        )

        gru_metrics = {
            "train": _eval_split_pair(
                train_seq.y_true[:, :, 0],
                train_seq.y_true[:, :, 1],
                gru_train_in,
                gru_train_out,
                cfg,
            ),
            "val": _eval_split_pair(
                val_seq.y_true[:, :, 0], val_seq.y_true[:, :, 1], gru_val_in, gru_val_out, cfg
            ),
            "test": _eval_split_pair(
                test_seq.y_true[:, :, 0], test_seq.y_true[:, :, 1], gru_test_in, gru_test_out, cfg
            ),
        }

        # Выбор лучшей модели по валидационному среднему MAPE (без подглядывания в test!).
        lgbm_val_avg = 0.5 * (
            float(lgbm_metrics["val"]["P_in"]["mape_mean_pct"])
            + float(lgbm_metrics["val"]["P_out"]["mape_mean_pct"])
        )
        gru_val_avg = 0.5 * (
            float(gru_metrics["val"]["P_in"]["mape_mean_pct"])
            + float(gru_metrics["val"]["P_out"]["mape_mean_pct"])
        )
        best_model_name = "LightGBM" if lgbm_val_avg <= gru_val_avg else "PyTorch GRU"

        lgbm_info = lgbm_model.train_info
        gru_info = gru_model.train_info
        stations_report[station] = {
            "autoplan_object": ap_mapping.get(station),
            "dataset_shape": list(df.shape),
            "n_features_tabular": int(train_tab.x.shape[1]),
            "n_features_seq": int(train_seq.x.shape[2]),
            "n_train_origins": len(train_tab.origins),
            "n_val_origins": len(val_tab.origins),
            "n_test_origins": len(test_tab.origins),
            "selected_best_model": best_model_name,
            "naive": {"val": naive_metrics_val, "test": naive_metrics_test},
            "autoplan_plan": {"test": plan_metrics_test},
            "LightGBM": {
                "metrics": lgbm_metrics,
                "best_params": lgbm_model.params,
                "best_iter_pin": lgbm_info.best_iter_pin if lgbm_info else None,
                "best_iter_pout": lgbm_info.best_iter_pout if lgbm_info else None,
                "train_seconds": lgbm_info.train_seconds if lgbm_info else None,
                "top_features_pin": lgbm_info.top_features_pin if lgbm_info else [],
                "top_features_pout": lgbm_info.top_features_pout if lgbm_info else [],
                "tuning_history": lgbm_tuning,
            },
            "PyTorch GRU": {
                "metrics": gru_metrics,
                "best_params": gru_model.params,
                "device": gru_info.device if gru_info else None,
                "epochs_ran": gru_info.epochs_ran if gru_info else None,
                "best_epoch": gru_info.best_epoch if gru_info else None,
                "best_val_loss": gru_info.best_val_loss if gru_info else None,
                "loss_fn": gru_info.loss_fn if gru_info else None,
                "optimizer": gru_info.optimizer if gru_info else None,
                "train_seconds": gru_info.train_seconds if gru_info else None,
                "tuning_history": gru_tuning,
            },
        }
        print(
            f"  -> {station} | Best(val): {best_model_name} | "
            f"LGBM test MAPE(in/out)={lgbm_metrics['test']['P_in']['mape_mean_pct']:.2f}%/"
            f"{lgbm_metrics['test']['P_out']['mape_mean_pct']:.2f}% | "
            f"GRU test MAPE(in/out)={gru_metrics['test']['P_in']['mape_mean_pct']:.2f}%/"
            f"{gru_metrics['test']['P_out']['mape_mean_pct']:.2f}% | "
            f"Naive={naive_metrics_test['P_in']['mape_mean_pct']:.2f}%/"
            f"{naive_metrics_test['P_out']['mape_mean_pct']:.2f}%"
        )

    pred_df = pd.DataFrame(all_pred_rows)
    pred_df.to_parquet(cfg.predictions_path, index=False)

    report: dict[str, Any] = {
        "project": (
            "Создание системы планирования электропотребления на основе "
            "прогнозирования входного и выходного давления"
        ),
        "author": "Хисматов Егор, группа ИПО-3",
        "version": "v1.0",
        "split": cfg.split.model_dump(),
        "thresholds": cfg.thresholds.model_dump(),
        "model_config": cfg.model.model_dump(),
        "hardware": _hardware_info(),
        "versions": _get_versions(),
        "stations": stations_report,
    }
    Path(cfg.metrics_report_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[4/4] Готово! Артефакты сохранены в {cfg.artifacts_dir}")
    return report


def main() -> None:
    """Точка входа CLI."""
    run_training()


if __name__ == "__main__":
    main()

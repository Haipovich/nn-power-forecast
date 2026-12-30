"""Сервисный слой загрузки артефактов и расчёта срезов для веб-интерфейса."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from power_forecast.config import ProjectConfig, ThresholdConfig
from power_forecast.models.metrics import compute_mae, compute_mape


def load_artifacts(
    config: ProjectConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Загружает предвычисленные тестовые прогнозы и JSON-отчёт метрик."""
    cfg = config or ProjectConfig()
    if not cfg.predictions_path.exists() or not cfg.metrics_report_path.exists():
        raise FileNotFoundError(
            "Артефакты обучения не найдены. Запустите: python -m power_forecast.pipeline.train"
        )
    preds = pd.read_parquet(cfg.predictions_path)
    preds["DateTime"] = pd.to_datetime(preds["DateTime"])
    report: dict[str, Any] = json.loads(cfg.metrics_report_path.read_text(encoding="utf-8"))
    return preds, report


def get_available_dates(preds: pd.DataFrame, station: str, model: str) -> list[str]:
    """Возвращает отсортированный список доступных суток прогноза."""
    sub = preds.loc[(preds["station"] == station) & (preds["model"] == model), "date"]
    return sorted(sub.unique().tolist())


def slice_daily_forecast(
    preds: pd.DataFrame,
    station: str,
    model: str,
    date_str: str,
) -> pd.DataFrame:
    """Выбирает почасовой прогноз за конкретные сутки и добавляет ошибки."""
    mask = (preds["station"] == station) & (preds["model"] == model) & (preds["date"] == date_str)
    df = preds.loc[mask].sort_values("DateTime").copy()
    for target in ("P_in", "P_out"):
        true_col = f"{target}_true"
        pred_col = f"{target}_pred"
        df[f"{target}_err"] = df[pred_col] - df[true_col]
        denom = np.maximum(np.abs(df[true_col].to_numpy(dtype=np.float64)), 1e-6)
        df[f"{target}_ape_pct"] = (
            np.abs(
                df[pred_col].to_numpy(dtype=np.float64) - df[true_col].to_numpy(dtype=np.float64)
            )
            / denom
            * 100.0
        )
    res: pd.DataFrame = pd.DataFrame(df)
    return res


def compute_slice_summary(
    df: pd.DataFrame,
    target: str,
    thresholds: ThresholdConfig | None = None,
) -> dict[str, float | bool]:
    """Считает MAPE, MAE и статус порога для выбранного среза."""
    cfg = thresholds or ThresholdConfig()
    y_true = df[f"{target}_true"].to_numpy(dtype=np.float64)
    y_pred = df[f"{target}_pred"].to_numpy(dtype=np.float64)
    mape = compute_mape(y_true, y_pred)
    mae = compute_mae(y_true, y_pred)
    return {
        "mape_pct": round(mape, 2),
        "mae": round(mae, 3),
        "passes_daily": bool(mape <= cfg.mape_daily_pct),
        "passes_mean": bool(mape <= cfg.mape_mean_pct),
    }


def build_summary_table(report: dict[str, Any]) -> pd.DataFrame:
    """Формирует сводную таблицу сравнения моделей по всем станциям (тест)."""
    rows: list[dict[str, Any]] = []
    for station, sdata in report["stations"].items():
        for model_name in ("LightGBM", "PyTorch GRU"):
            m_test = sdata[model_name]["metrics"]["test"]
            rows.append(
                {
                    "КС": station,
                    "Модель": model_name,
                    "Лучшая (val)": "Да" if sdata["selected_best_model"] == model_name else "",
                    "P_in MAPE %": m_test["P_in"]["mape_mean_pct"],
                    "P_in MAE": m_test["P_in"]["mae"],
                    "P_in суток ≤5%": f"{m_test['P_in']['daily_pass_rate'] * 100:.1f}%",
                    "P_out MAPE %": m_test["P_out"]["mape_mean_pct"],
                    "P_out MAE": m_test["P_out"]["mae"],
                    "P_out суток ≤5%": f"{m_test['P_out']['daily_pass_rate'] * 100:.1f}%",
                }
            )
        n_test = sdata["naive"]["test"]
        rows.append(
            {
                "КС": station,
                "Модель": "Naive Persistence",
                "Лучшая (val)": "",
                "P_in MAPE %": n_test["P_in"]["mape_mean_pct"],
                "P_in MAE": n_test["P_in"]["mae"],
                "P_in суток ≤5%": f"{n_test['P_in']['daily_pass_rate'] * 100:.1f}%",
                "P_out MAPE %": n_test["P_out"]["mape_mean_pct"],
                "P_out MAE": n_test["P_out"]["mae"],
                "P_out суток ≤5%": f"{n_test['P_out']['daily_pass_rate'] * 100:.1f}%",
            }
        )
        plan_test = sdata.get("autoplan_plan", {}).get("test")
        if plan_test is not None:
            rows.append(
                {
                    "КС": station,
                    "Модель": f"Автоплан P_Plan (Obj {sdata['autoplan_object']})",
                    "Лучшая (val)": "",
                    "P_in MAPE %": plan_test["P_in"]["mape_mean_pct"],
                    "P_in MAE": plan_test["P_in"]["mae"],
                    "P_in суток ≤5%": f"{plan_test['P_in']['daily_pass_rate'] * 100:.1f}%",
                    "P_out MAPE %": plan_test["P_out"]["mape_mean_pct"],
                    "P_out MAE": plan_test["P_out"]["mae"],
                    "P_out суток ≤5%": f"{plan_test['P_out']['daily_pass_rate'] * 100:.1f}%",
                }
            )
    out_df: pd.DataFrame = pd.DataFrame(rows)
    return out_df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Сериализует таблицу в UTF-8 BOM CSV для корректного открытия в Excel."""
    raw_csv: str = df.to_csv(index=False, sep=";")
    return raw_csv.encode("utf-8-sig")

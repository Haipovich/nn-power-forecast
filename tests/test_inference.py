"""Тесты сервисного слоя инференса и сводных таблиц для Streamlit."""

from __future__ import annotations

import pandas as pd

from power_forecast.pipeline.inference import (
    build_summary_table,
    compute_slice_summary,
    dataframe_to_csv_bytes,
    get_available_dates,
    slice_daily_forecast,
)


def test_inference_slicing_and_csv_export() -> None:
    preds = pd.DataFrame(
        {
            "station": ["КС-15"] * 4,
            "model": ["LightGBM"] * 4,
            "date": ["2023-12-01"] * 2 + ["2023-12-02"] * 2,
            "DateTime": pd.date_range("2023-12-01", periods=4, freq="h"),
            "horizon": [1, 2, 1, 2],
            "P_in_true": [40.0, 40.0, 41.0, 41.0],
            "P_in_pred": [40.4, 39.6, 41.0, 41.0],
            "P_in_low": [39.0, 39.0, 40.0, 40.0],
            "P_in_high": [41.0, 41.0, 42.0, 42.0],
            "P_out_true": [50.0, 50.0, 50.0, 50.0],
            "P_out_pred": [50.5, 49.5, 50.0, 50.0],
            "P_out_low": [49.0, 49.0, 49.0, 49.0],
            "P_out_high": [51.0, 51.0, 51.0, 51.0],
        }
    )
    dates = get_available_dates(preds, "КС-15", "LightGBM")
    assert dates == ["2023-12-01", "2023-12-02"]

    daily = slice_daily_forecast(preds, "КС-15", "LightGBM", "2023-12-01")
    assert len(daily) == 2
    assert "P_in_ape_pct" in daily.columns

    summary = compute_slice_summary(daily, "P_in")
    assert summary["mape_pct"] == 1.0
    assert summary["passes_daily"] is True

    csv_bytes = dataframe_to_csv_bytes(daily)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM


def test_build_summary_table() -> None:
    sample_metrics = {
        "P_in": {"mape_mean_pct": 2.1, "mae": 0.8, "daily_pass_rate": 0.9},
        "P_out": {"mape_mean_pct": 1.8, "mae": 0.7, "daily_pass_rate": 0.95},
    }
    report = {
        "stations": {
            "КС-15": {
                "selected_best_model": "LightGBM",
                "autoplan_object": 1,
                "LightGBM": {"metrics": {"test": sample_metrics}},
                "PyTorch GRU": {"metrics": {"test": sample_metrics}},
                "naive": {"test": sample_metrics},
                "autoplan_plan": {"test": sample_metrics},
            }
        }
    }
    df = build_summary_table(report)
    assert len(df) == 4
    assert "P_in MAPE %" in df.columns

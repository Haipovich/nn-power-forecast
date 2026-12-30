"""Тесты загрузки данных и приведения к почасовой сетке."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from power_forecast.data.loader import _to_float32_series, load_grs_features, load_ks_series


def test_to_float32_series_handles_comma_and_null() -> None:
    s = pd.Series(["38,9", "46.2", "NULL", "null", "", None])
    res = _to_float32_series(s)
    assert res.dtype == "float32"
    assert abs(float(res.iloc[0]) - 38.9) < 1e-4
    assert abs(float(res.iloc[1]) - 46.2) < 1e-4
    assert res.iloc[2:].isna().all()


def test_load_ks_series_resamples_hourly_and_fills_gaps(tmp_path: Path) -> None:
    csv_text = (
        "ObjectID;DateTime;P_in;P_out;T_in;T_out;Tnv;T_avo;E;6p;PNA;GPAinwork;20kp;Schema1;Schema2\n"
        "2010;2023-01-01 00:00:00;40,0;48,0;10;20;-5;NULL;1,1;0;-5;2;0;21;0\n"
        "2010;2023-01-01 02:00:00;42,0;50,0;11;21;-6;NULL;1,2;0;-5;2;0;21;0\n"
        "2010;2023-01-01 04:00:00;NULL;52,0;12;22;-7;NULL;1,3;0;-5;2;0;21;0\n"
    )
    (tmp_path / "КС-15P_in_out.csv").write_text(csv_text, encoding="utf-8")

    df = load_ks_series(tmp_path, "КС-15")
    assert len(df) == 5
    assert "T_avo" not in df.columns  # полностью пустой столбец удалён
    assert abs(float(df.loc["2023-01-01 01:00:00", "P_in"]) - 41.0) < 1e-4
    assert df["P_in"].isna().sum() == 0
    assert df["P_in_is_missing"].iloc[1] == 1.0


def test_load_grs_features_uses_only_train_correlation(tmp_path: Path) -> None:
    grs_dir = tmp_path / "ГРС"
    grs_dir.mkdir()
    idx = pd.date_range("2023-01-01", periods=100, freq="2h")
    ks_hourly = pd.date_range("2023-01-01", periods=199, freq="h")
    ks_df = pd.DataFrame(
        {
            "P_in": pd.Series(range(len(ks_hourly)), index=ks_hourly, dtype="float32"),
            "P_out": pd.Series(range(len(ks_hourly)), index=ks_hourly, dtype="float32"),
        }
    )
    # Идеально коррелирующий ряд ГРС
    pd.DataFrame(
        {
            "ObjectID": 1,
            "DateTime": idx.strftime("%Y-%m-%d %H:%M:%S"),
            "P_in": [f"{i},5" for i in range(len(idx))],
            "T_in": [f"{i}" for i in range(len(idx))],
            "Qh": ["5,0"] * len(idx),  # константный — должен отфильтроваться
        }
    ).to_csv(grs_dir / "1. Test.csv", sep=";", index=False)

    grs_df = load_grs_features(
        tmp_path,
        ks_hourly,
        ks_df,
        train_end=pd.Timestamp("2023-01-05"),
        top_k=2,
    )
    assert grs_df.shape[1] == 2
    assert all("Qh" not in c for c in grs_df.columns)

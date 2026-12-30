"""Загрузка и приведение сырых данных КС, ГРС, погоды и планов к почасовой сетке."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from power_forecast.config import KEY_WEATHER_STATIONS, ProjectConfig

KS_NUMERIC_COLS: tuple[str, ...] = (
    "P_in",
    "P_out",
    "T_in",
    "T_out",
    "Tnv",
    "T_avo",
    "E",
    "6p",
    "PNA",
    "GPAinwork",
    "20kp",
    "Schema1",
    "Schema2",
)


def _to_float32_series(series: pd.Series[Any]) -> pd.Series[float]:
    """Преобразует строковый столбец с десятичной запятой и 'NULL' в float32."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", ".", regex=False)
        .replace({"NULL": pd.NA, "null": pd.NA, "": pd.NA})
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return numeric.astype("float32")


def _clean_hourly_index(df: pd.DataFrame, dt_col: str = "DateTime") -> pd.DataFrame:
    """Парсит даты, удаляет дубликаты и приводит DataFrame к часовому индексу."""
    out = df.copy()
    out[dt_col] = pd.to_datetime(out[dt_col], errors="coerce")
    out = out.dropna(subset=[dt_col]).sort_values(dt_col)
    out = out.drop_duplicates(subset=[dt_col], keep="last").set_index(dt_col)
    res: pd.DataFrame = pd.DataFrame(out)
    return res


def load_ks_series(raw_dir: Path, station: str) -> pd.DataFrame:
    """Читает телеметрию КС и переводит на непрерывную почасовую сетку."""
    csv_path = raw_dir / f"{station}P_in_out.csv"
    df = pd.read_csv(csv_path, sep=";", na_values=["NULL", "null", ""])
    df = _clean_hourly_index(df, dt_col="DateTime")

    numeric_cols = [c for c in KS_NUMERIC_COLS if c in df.columns]
    parsed: dict[str, pd.Series[float]] = {c: _to_float32_series(df[c]) for c in numeric_cols}
    result = pd.DataFrame(parsed, index=df.index)

    hourly_index = pd.date_range(result.index.min(), result.index.max(), freq="h")
    result = result.reindex(hourly_index)
    result.index.name = "DateTime"

    # Флаги реальных пропусков до заполнения (исключая регулярный 2-часовой шаг).
    for col in ("P_in", "P_out"):
        if col in result.columns:
            result[f"{col}_is_missing"] = result[col].isna().astype("float32")

    # Заполняем короткие разрывы линейной интерполяцией по времени, края — ffill/bfill.
    result = result.interpolate(method="time", limit=6).ffill().bfill()
    # Удаляем полностью пустые столбцы (например, T_avo на части станций).
    result = result.dropna(axis=1, how="all")
    out: pd.DataFrame = result.astype("float32")
    return out


def load_grs_features(
    raw_dir: Path,
    hourly_index: pd.DatetimeIndex,
    ks_df: pd.DataFrame,
    train_end: pd.Timestamp,
    top_k: int = 10,
    max_missing_ratio: float = 0.30,
) -> pd.DataFrame:
    """Отбирает top-K признаков ГРС по корреляции с P_in/P_out строго на train."""
    grs_dir = raw_dir / "ГРС"
    if top_k <= 0 or not grs_dir.exists():
        empty_grs: pd.DataFrame = pd.DataFrame(index=hourly_index)
        return empty_grs

    train_mask = hourly_index <= train_end
    target_train = ks_df.loc[train_mask, ["P_in", "P_out"]]
    if target_train.empty:
        empty_train: pd.DataFrame = pd.DataFrame(index=hourly_index)
        return empty_train

    candidates: list[tuple[float, str, pd.Series[float]]] = []
    csv_files = sorted(
        p for p in grs_dir.glob("*.csv") if ".ipynb_checkpoints" not in p.parts and p.is_file()
    )

    for csv_path in csv_files:
        try:
            raw = pd.read_csv(csv_path, sep=";", na_values=["NULL", "null", ""])
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        if "DateTime" not in raw.columns:
            continue

        indexed = _clean_hourly_index(raw, dt_col="DateTime")
        stem = csv_path.stem
        for col in ("P_in", "T_in", "Qh"):
            if col not in indexed.columns:
                continue
            series = _to_float32_series(indexed[col]).reindex(hourly_index)
            # Исходный шаг 2 часа: ожидаем ~50% значений, отбрасываем ряды с большими дырами.
            observed_ratio = float(series.notna().mean())
            if observed_ratio < 0.5 * (1.0 - max_missing_ratio):
                continue
            filled = series.interpolate(method="time", limit=12).ffill().bfill()
            train_series = filled.loc[train_mask]
            if float(train_series.std()) < 1e-6:
                continue
            corr_in = abs(float(train_series.corr(target_train["P_in"])))
            corr_out = abs(float(train_series.corr(target_train["P_out"])))
            score = np.nanmax([corr_in, corr_out])
            if not np.isfinite(score):
                continue
            candidates.append((float(score), f"grs_{stem}_{col}", filled.astype("float32")))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:top_k]
    if not selected:
        empty_sel: pd.DataFrame = pd.DataFrame(index=hourly_index)
        return empty_sel
    grs_out: pd.DataFrame = pd.DataFrame({name: s for _, name, s in selected}, index=hourly_index)
    return grs_out


def _find_weather_files(weather_dir: Path, max_stations: int) -> list[Path]:
    """Подбирает приоритетные метеостанции из папки weather/."""
    all_files = sorted(weather_dir.glob("*.xlsx"))
    if not all_files or max_stations <= 0:
        return []

    by_lower_stem = {p.stem.lower(): p for p in all_files}
    chosen: list[Path] = []
    for name in KEY_WEATHER_STATIONS:
        match = by_lower_stem.get(name.lower())
        if match is not None and match not in chosen:
            chosen.append(match)
        if len(chosen) >= max_stations:
            return chosen

    for path in all_files:
        if path not in chosen:
            chosen.append(path)
        if len(chosen) >= max_stations:
            break
    return chosen


def load_weather_features(
    raw_dir: Path,
    hourly_index: pd.DatetimeIndex,
    max_stations: int = 8,
) -> pd.DataFrame:
    """Загружает температуру (T) и атмосферное давление (Po) с метеостанций."""
    weather_dir = raw_dir / "weather"
    if max_stations <= 0 or not weather_dir.exists():
        empty_wx: pd.DataFrame = pd.DataFrame(index=hourly_index)
        return empty_wx

    files = _find_weather_files(weather_dir, max_stations)
    cols: dict[str, pd.Series[float]] = {}
    for xlsx_path in files:
        try:
            df = pd.read_excel(xlsx_path, engine="openpyxl")
        except (OSError, ValueError):
            continue
        time_cols = [c for c in df.columns if "время" in str(c).lower()]
        if not time_cols:
            continue
        dt_col = time_cols[0]
        keep = [dt_col] + [c for c in ("T", "Po") if c in df.columns]
        if len(keep) == 1:
            continue
        sub = df[keep].copy()
        sub[dt_col] = pd.to_datetime(sub[dt_col], format="%d.%m.%Y %H:%M", errors="coerce")
        sub = sub.dropna(subset=[dt_col]).sort_values(dt_col).drop_duplicates(subset=[dt_col])
        sub = sub.set_index(dt_col)
        for col in ("T", "Po"):
            if col not in sub.columns:
                continue
            s = pd.to_numeric(sub[col], errors="coerce").astype("float32")
            s = s.reindex(hourly_index.union(s.index)).sort_index()
            s = s.interpolate(method="time", limit=12).reindex(hourly_index).ffill().bfill()
            if float(s.isna().mean()) < 0.2:
                cols[f"wx_{xlsx_path.stem}_{col}"] = s.astype("float32")

    wx_out: pd.DataFrame = pd.DataFrame(cols, index=hourly_index)
    return wx_out


def load_autoplan_pressure(
    raw_dir: Path,
    ks_dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """Сопоставляет коды Object из Автоплан давление/ с КС по минимальному MAE."""
    ap_dir = raw_dir / "Автоплан давление"
    p_in_path = ap_dir / "P_in_Plan_Fact.csv"
    p_out_path = ap_dir / "P_out_Plan_Fact.csv"
    empty_plans = {st: pd.DataFrame() for st in ks_dfs}
    empty_map: dict[str, int | None] = {st: None for st in ks_dfs}
    if not p_in_path.exists() or not p_out_path.exists():
        return empty_plans, empty_map

    in_df = pd.read_csv(p_in_path, sep=";")
    out_df = pd.read_csv(p_out_path, sep=";")
    for frame in (in_df, out_df):
        frame["Data"] = pd.to_datetime(frame["Data"], errors="coerce")
        frame["P_Plan"] = _to_float32_series(frame["P_Plan"])
        frame["P_Fact"] = _to_float32_series(frame["P_Fact"])

    objects = sorted(set(in_df["Object"].dropna().astype(int).tolist()))
    used_objects: set[int] = set()
    mapping: dict[str, int | None] = {}
    plans: dict[str, pd.DataFrame] = {}

    for station, ks_df in ks_dfs.items():
        best_obj: int | None = None
        best_mae = float("inf")
        for obj in objects:
            if obj in used_objects:
                continue
            sub_in = (
                in_df.loc[in_df["Object"] == obj, ["Data", "P_Fact"]]
                .dropna()
                .drop_duplicates("Data")
                .set_index("Data")["P_Fact"]
            )
            sub_out = (
                out_df.loc[out_df["Object"] == obj, ["Data", "P_Fact"]]
                .dropna()
                .drop_duplicates("Data")
                .set_index("Data")["P_Fact"]
            )
            joined = pd.concat(
                [ks_df[["P_in", "P_out"]], sub_in.rename("ap_in"), sub_out.rename("ap_out")],
                axis=1,
                join="inner",
            ).dropna()
            if len(joined) < 1000:
                continue
            mae = float(
                0.5
                * (
                    (joined["P_in"] - joined["ap_in"]).abs().mean()
                    + (joined["P_out"] - joined["ap_out"]).abs().mean()
                )
            )
            if mae < best_mae:
                best_mae = mae
                best_obj = obj

        # Порог разумности совпадения фактических рядов (кгс/см²).
        if best_obj is not None and best_mae < 2.0:
            used_objects.add(best_obj)
            mapping[station] = best_obj
            p_in_plan = (
                in_df.loc[in_df["Object"] == best_obj, ["Data", "P_Plan"]]
                .drop_duplicates("Data")
                .set_index("Data")["P_Plan"]
                .rename("P_in_plan")
            )
            p_out_plan = (
                out_df.loc[out_df["Object"] == best_obj, ["Data", "P_Plan"]]
                .drop_duplicates("Data")
                .set_index("Data")["P_Plan"]
                .rename("P_out_plan")
            )
            plans[station] = pd.concat([p_in_plan, p_out_plan], axis=1).sort_index()
        else:
            mapping[station] = None
            plans[station] = pd.DataFrame()

    return plans, mapping


def build_station_dataset(
    config: ProjectConfig,
    station: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Собирает и кэширует полную почасовую витрину признаков для станции."""
    cache_path = config.cache_dir / f"{station}.parquet"
    if use_cache and cache_path.exists():
        cached: pd.DataFrame = pd.read_parquet(cache_path)
        return cached

    ks_df = load_ks_series(config.raw_data_dir, station)
    hourly_index = pd.DatetimeIndex(ks_df.index)
    train_end = pd.Timestamp(config.split.train_end)
    grs_df = load_grs_features(
        config.raw_data_dir,
        hourly_index,
        ks_df,
        train_end=train_end,
        top_k=config.model.top_k_grs,
    )
    wx_df = load_weather_features(
        config.raw_data_dir,
        hourly_index,
        max_stations=config.model.max_weather_stations,
    )
    dataset: pd.DataFrame = (
        pd.concat([ks_df, grs_df, wx_df], axis=1).ffill().bfill().astype("float32")
    )

    if use_cache:
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(cache_path)
    return dataset

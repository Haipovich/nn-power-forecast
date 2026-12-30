"""Одностраничный веб-интерфейс MVP на Streamlit для прогноза P_in и P_out."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from power_forecast.config import ProjectConfig
from power_forecast.pipeline.inference import (
    build_summary_table,
    compute_slice_summary,
    dataframe_to_csv_bytes,
    get_available_dates,
    load_artifacts,
    slice_daily_forecast,
)


@st.cache_data(show_spinner=False)
def _cached_load() -> tuple[pd.DataFrame, dict[str, Any]]:
    return load_artifacts(ProjectConfig())


def _build_forecast_figure(df: pd.DataFrame, target: str, title: str) -> go.Figure:
    """Строит интерактивный график прогноза, 90% ДИ, факта и исторического плана."""
    fig = go.Figure()
    x = df["DateTime"]
    low = df[f"{target}_low"]
    high = df[f"{target}_high"]

    fig.add_trace(
        go.Scatter(
            x=x,
            y=high,
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=low,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name="90% доверительный интервал",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[f"{target}_pred"],
            mode="lines+markers",
            name="Прогноз модели",
            line={"color": "#1f77b4", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[f"{target}_true"],
            mode="lines+markers",
            name="Факт",
            line={"color": "#2ca02c", "width": 2.5},
        )
    )
    plan_col = f"{target}_plan"
    if plan_col in df.columns and df[plan_col].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df[plan_col],
                mode="lines",
                name="Исторический план (P_Plan)",
                line={"color": "#ff7f0e", "width": 2, "dash": "dash"},
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Время",
        yaxis_title="Давление, кгс/см²",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=380,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Прогноз давления КС — MVP",
        page_icon="⚡",
        layout="wide",
    )
    st.title("Планирование электропотребления: прогноз давления КС")
    st.caption(
        "MVP по курсу «Математические основы ИНС» · Хисматов Егор (ИПО-3) · "
        "Тестовый период: декабрь 2023 г. (горизонт 24 часа)"
    )

    try:
        preds, report = _cached_load()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    stations = list(report["stations"].keys())
    with st.sidebar:
        st.header("Параметры прогноза")
        station_sel = st.selectbox("Компрессорная станция", stations, index=0) or stations[0]
        station = str(station_sel)
        best_model = str(report["stations"][station]["selected_best_model"])
        model_options = [
            f"Лучшая по val ({best_model})",
            "LightGBM",
            "PyTorch GRU",
        ]
        chosen_label = st.selectbox("Модель", model_options, index=0) or model_options[0]
        model_name = str(best_model) if chosen_label.startswith("Лучшая") else chosen_label

        dates = get_available_dates(preds, station, model_name)
        selected_date = st.selectbox("Сутки (декабрь 2023)", dates, index=0) or dates[0]
        target_mode = (
            st.radio("Отображаемый параметр", ["Оба (P_in и P_out)", "P_in", "P_out"])
            or "Оба (P_in и P_out)"
        )

    station_name = str(station)
    daily_df = slice_daily_forecast(preds, station_name, model_name, selected_date)
    month_df = preds.loc[(preds["station"] == station_name) & (preds["model"] == model_name)].copy()
    month_metrics = report["stations"][station_name][model_name]["metrics"]["test"]
    thresholds = report["thresholds"]

    tab_daily, tab_summary = st.tabs(["Суточный прогноз", "Сравнение моделей (все КС)"])

    with tab_daily:
        st.subheader(f"{station} · {model_name} · {selected_date}")
        col1, col2, col3, col4 = st.columns(4)
        pin_day = compute_slice_summary(daily_df, "P_in")
        pout_day = compute_slice_summary(daily_df, "P_out")

        col1.metric(
            "P_in MAPE (сутки)",
            f"{pin_day['mape_pct']:.2f}%",
            delta=f"MAE {pin_day['mae']:.3f} | порог ≤ {thresholds['mape_daily_pct']:.0f}%",
            delta_color="normal" if pin_day["passes_daily"] else "inverse",
        )
        col2.metric(
            "P_out MAPE (сутки)",
            f"{pout_day['mape_pct']:.2f}%",
            delta=f"MAE {pout_day['mae']:.3f} | порог ≤ {thresholds['mape_daily_pct']:.0f}%",
            delta_color="normal" if pout_day["passes_daily"] else "inverse",
        )
        col3.metric(
            "P_in MAPE (весь месяц)",
            f"{month_metrics['P_in']['mape_mean_pct']:.2f}%",
            delta=(
                f"суток ≤5%: {month_metrics['P_in']['daily_pass_rate'] * 100:.1f}% "
                f"| порог ≤ {thresholds['mape_mean_pct']:.0f}%"
            ),
            delta_color="normal" if month_metrics["P_in"]["passes_mean_threshold"] else "inverse",
        )
        col4.metric(
            "P_out MAPE (весь месяц)",
            f"{month_metrics['P_out']['mape_mean_pct']:.2f}%",
            delta=(
                f"суток ≤5%: {month_metrics['P_out']['daily_pass_rate'] * 100:.1f}% "
                f"| порог ≤ {thresholds['mape_mean_pct']:.0f}%"
            ),
            delta_color="normal" if month_metrics["P_out"]["passes_mean_threshold"] else "inverse",
        )

        show_targets = ["P_in", "P_out"] if target_mode.startswith("Оба") else [target_mode]
        for tgt in show_targets:
            label = "Входное давление (P_in)" if tgt == "P_in" else "Выходное давление (P_out)"
            st.plotly_chart(
                _build_forecast_figure(daily_df, tgt, f"{label} — {station}, {selected_date}"),
                width="stretch",
            )

        st.markdown("#### Почасовая таблица значений")
        display_cols = ["DateTime", "horizon"]
        for tgt in show_targets:
            display_cols.extend(
                [
                    f"{tgt}_pred",
                    f"{tgt}_low",
                    f"{tgt}_high",
                    f"{tgt}_true",
                    f"{tgt}_err",
                    f"{tgt}_ape_pct",
                ]
            )
            if f"{tgt}_plan" in daily_df.columns and daily_df[f"{tgt}_plan"].notna().any():
                display_cols.append(f"{tgt}_plan")
        daily_view = daily_df[display_cols].copy()
        daily_num = daily_view.select_dtypes(include="number").columns
        daily_view[daily_num] = daily_view[daily_num].round(3)
        st.table(daily_view.style.hide(axis="index").format(precision=3))

        daily_export = daily_df[display_cols].copy()
        daily_export[daily_num] = daily_export[daily_num].round(4)
        month_export = month_df.copy()
        month_num = month_export.select_dtypes(include="number").columns
        month_export[month_num] = month_export[month_num].round(4)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Скачать прогноз за сутки (CSV)",
            data=dataframe_to_csv_bytes(daily_export),
            file_name=f"{station}_{model_name}_{selected_date}.csv".replace(" ", "_"),
            mime="text/csv",
        )
        dl2.download_button(
            label="Скачать прогноз за весь тестовый месяц (CSV)",
            data=dataframe_to_csv_bytes(month_export),
            file_name=f"{station}_{model_name}_dec2023.csv".replace(" ", "_"),
            mime="text/csv",
        )

    with tab_summary:
        st.subheader("Сводное сравнение моделей на тесте (декабрь 2023)")
        summary_df = build_summary_table(report)
        st.table(summary_df.style.hide(axis="index").format(precision=2))
        st.info(
            f"Целевые пороги ТЗ (зафиксированы до обучения): среднее MAPE ≤ "
            f"{thresholds['mape_mean_pct']:.1f}%, суточное MAPE ≤ "
            f"{thresholds['mape_daily_pct']:.1f}% не менее чем на "
            f"{thresholds['daily_pass_rate'] * 100:.0f}% суток."
        )


if __name__ == "__main__":
    main()

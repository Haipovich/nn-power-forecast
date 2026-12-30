"""Типизированная конфигурация проекта прогнозирования давления КС."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_STATIONS: tuple[str, ...] = ("КС-15", "КС-16", "КС-17", "КС-19")
DEFAULT_TARGETS: tuple[str, ...] = ("P_in", "P_out")
KEY_WEATHER_STATIONS: tuple[str, ...] = (
    "Акъяр",
    "Беляевка",
    "златоуст",
    "Краснощеково",
    "Кувандык",
    "магнитогорск",
    "Орск",
    "Челябинск",
)


class SplitConfig(BaseModel):
    """Границы строго хронологического разбиения (без утечек из будущего)."""

    train_end: str = "2023-10-31 23:00:00"
    val_start: str = "2023-11-01 00:00:00"
    val_end: str = "2023-11-30 23:00:00"
    test_start: str = "2023-12-01 00:00:00"
    test_end: str = "2023-12-31 23:00:00"


class ThresholdConfig(BaseModel):
    """Пороги метрик, зафиксированные в ТЗ до запуска экспериментов."""

    mape_mean_pct: float = 3.0
    mape_daily_pct: float = 5.0
    daily_pass_rate: float = 0.85


class ModelConfig(BaseModel):
    """Общие гиперпараметры окна, горизонта и обучения моделей."""

    horizon: int = Field(default=24, ge=1)
    seq_len: int = Field(default=72, ge=24)
    lags: tuple[int, ...] = (1, 2, 4, 6, 12, 24, 48, 72, 168)
    rolling_windows: tuple[int, ...] = (24, 72, 168)
    top_k_grs: int = Field(default=10, ge=0)
    max_weather_stations: int = Field(default=8, ge=0)
    train_stride_hours: int = Field(default=2, ge=1)
    interval_alpha: float = Field(default=0.10, gt=0.0, lt=0.5)
    random_seed: int = 42
    gru_epochs: int = Field(default=30, ge=1)
    gru_patience: int = Field(default=6, ge=1)
    gru_batch_size: int = Field(default=128, ge=8)


class ProjectConfig(BaseModel):
    """Корневая конфигурация путей и параметров пайплайна."""

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    stations: tuple[str, ...] = DEFAULT_STATIONS
    targets: tuple[str, ...] = DEFAULT_TARGETS
    split: SplitConfig = Field(default_factory=SplitConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)

    @property
    def raw_data_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_dir / "cache"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def predictions_path(self) -> Path:
        return self.artifacts_dir / "test_predictions.parquet"

    @property
    def metrics_report_path(self) -> Path:
        return self.artifacts_dir / "metrics_report.json"

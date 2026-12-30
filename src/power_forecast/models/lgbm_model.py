"""Обёртка над LightGBM для прогнозирования дельт P_in и P_out."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from power_forecast.data.features import TabularSplit

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class LGBMTrainInfo:
    """Метаданные обучения LightGBM для отчёта."""

    params: dict[str, Any]
    best_iter_pin: int
    best_iter_pout: int
    train_seconds: float
    feature_names: list[str]
    top_features_pin: list[tuple[str, float]]
    top_features_pout: list[tuple[str, float]]


class LGBMForecaster:
    """Пара моделей LightGBM (для P_in и P_out), прогнозирующих дельты давления."""

    def __init__(self, params: dict[str, Any] | None = None, random_seed: int = 42) -> None:
        base_params: dict[str, Any] = {
            "n_estimators": 1200,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 40,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": random_seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            base_params.update(params)
        self.params = base_params
        self.model_pin = lgb.LGBMRegressor(**self.params)
        self.model_pout = lgb.LGBMRegressor(**self.params)
        self.feature_names: list[str] = []
        self.train_info: LGBMTrainInfo | None = None

    def fit(self, train: TabularSplit, val: TabularSplit) -> LGBMTrainInfo:
        """Обучает обе модели с ранней остановкой по валидационному MAE."""
        start = time.perf_counter()
        self.feature_names = list(train.x.columns)

        from collections.abc import Callable

        callbacks: list[Callable[..., Any]] = [
            lgb.early_stopping(stopping_rounds=60, verbose=False)
        ]
        self.model_pin.fit(
            train.x,
            train.y_pin_delta,
            eval_set=[(val.x, val.y_pin_delta)],
            eval_metric="mae",
            callbacks=callbacks,
        )
        self.model_pout.fit(
            train.x,
            train.y_pout_delta,
            eval_set=[(val.x, val.y_pout_delta)],
            eval_metric="mae",
            callbacks=callbacks,
        )
        elapsed = time.perf_counter() - start

        imp_pin = sorted(
            zip(self.feature_names, map(float, self.model_pin.feature_importances_), strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )[:10]
        imp_pout = sorted(
            zip(self.feature_names, map(float, self.model_pout.feature_importances_), strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )[:10]

        best_pin = int(self.model_pin.best_iteration_ or self.params["n_estimators"])
        best_pout = int(self.model_pout.best_iteration_ or self.params["n_estimators"])
        info = LGBMTrainInfo(
            params=dict(self.params),
            best_iter_pin=best_pin,
            best_iter_pout=best_pout,
            train_seconds=round(elapsed, 2),
            feature_names=self.feature_names,
            top_features_pin=imp_pin,
            top_features_pout=imp_pout,
        )
        self.train_info = info
        return info

    def predict_2d(self, split: TabularSplit, horizon: int) -> tuple[FloatArray, FloatArray]:
        """Возвращает прогнозы (P_in, P_out) формы ``(n_origins, horizon)``."""
        pred_pin_delta = np.asarray(self.model_pin.predict(split.x), dtype=np.float32)
        pred_pout_delta = np.asarray(self.model_pout.predict(split.x), dtype=np.float32)
        pred_pin = (split.last_pin + pred_pin_delta).reshape(-1, horizon)
        pred_pout = (split.last_pout + pred_pout_delta).reshape(-1, horizon)
        return pred_pin, pred_pout

    def save(self, path: Path) -> None:
        """Сохраняет пару моделей и метаданные на диск."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "params": self.params,
                "model_pin": self.model_pin,
                "model_pout": self.model_pout,
                "feature_names": self.feature_names,
                "train_info": self.train_info,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> LGBMForecaster:
        """Загружает сохранённую модель LightGBM с диска."""
        payload = joblib.load(path)
        inst = cls(params=payload["params"])
        inst.model_pin = payload["model_pin"]
        inst.model_pout = payload["model_pout"]
        inst.feature_names = payload["feature_names"]
        inst.train_info = payload["train_info"]
        return inst

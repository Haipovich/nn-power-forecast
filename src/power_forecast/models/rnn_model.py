"""Multi-step рекуррентная нейросеть (PyTorch GRU) для прогноза P_in и P_out."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from power_forecast.data.features import SequenceSplit

FloatArray = npt.NDArray[np.float32]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiStepGRU(nn.Module):
    """2-слойная GRU, предсказывающая дельты P_in и P_out на весь горизонт разом."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 24,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        pred: torch.Tensor = self.head(last_hidden)
        return pred.view(-1, self.horizon, 2)


@dataclass(frozen=True)
class GRUTrainInfo:
    """Метаданные обучения GRU для отчёта."""

    params: dict[str, Any]
    device: str
    epochs_ran: int
    best_epoch: int
    best_val_loss: float
    train_seconds: float
    loss_fn: str
    optimizer: str


class GRUForecaster:
    """Обёртка обучения, early stopping, сохранения и инференса для MultiStepGRU."""

    def __init__(
        self,
        input_size: int,
        horizon: int = 24,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        epochs: int = 30,
        patience: int = 6,
        random_seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.params: dict[str, Any] = {
            "input_size": input_size,
            "horizon": horizon,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "epochs": epochs,
            "patience": patience,
            "random_seed": random_seed,
        }
        chosen_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(chosen_device)
        _set_seed(random_seed)
        self.model = MultiStepGRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            dropout=dropout,
        ).to(self.device)
        self.train_info: GRUTrainInfo | None = None

    def fit(self, train: SequenceSplit, val: SequenceSplit) -> GRUTrainInfo:
        """Обучает сеть с HuberLoss, AdamW, ReduceLROnPlateau и early stopping."""
        _set_seed(int(self.params["random_seed"]))
        start = time.perf_counter()

        train_ds = TensorDataset(
            torch.from_numpy(train.x),
            torch.from_numpy(train.y_delta),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=int(self.params["batch_size"]),
            shuffle=True,
        )
        val_x = torch.from_numpy(val.x).to(self.device)
        val_y = torch.from_numpy(val.y_delta).to(self.device)

        criterion = nn.HuberLoss(delta=1.0)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )

        best_val_loss = float("inf")
        best_epoch = 1
        best_weights = copy.deepcopy(self.model.state_dict())
        no_improve = 0
        epochs_ran = 0
        max_epochs = int(self.params["epochs"])
        patience = int(self.params["patience"])

        for epoch in range(1, max_epochs + 1):
            epochs_ran = epoch
            self.model.train()
            for bx, by in train_loader:
                bx_dev = bx.to(self.device)
                by_dev = by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                preds = self.model(bx_dev)
                loss = criterion(preds, by_dev)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_preds = self.model(val_x)
                val_loss = float(criterion(val_preds, val_y).item())

            scheduler.step(val_loss)
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_epoch = epoch
                best_weights = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        self.model.load_state_dict(best_weights)
        elapsed = time.perf_counter() - start
        info = GRUTrainInfo(
            params=dict(self.params),
            device=str(self.device),
            epochs_ran=epochs_ran,
            best_epoch=best_epoch,
            best_val_loss=round(best_val_loss, 6),
            train_seconds=round(elapsed, 2),
            loss_fn="HuberLoss(delta=1.0)",
            optimizer="AdamW",
        )
        self.train_info = info
        return info

    def predict_2d(self, split: SequenceSplit) -> tuple[FloatArray, FloatArray]:
        """Возвращает прогнозы (P_in, P_out) формы ``(n_origins, horizon)``."""
        self.model.eval()
        preds_list: list[FloatArray] = []
        batch_size = 512
        with torch.no_grad():
            for start in range(0, len(split.x), batch_size):
                bx = torch.from_numpy(split.x[start : start + batch_size]).to(self.device)
                out = self.model(bx).cpu().numpy().astype(np.float32)
                preds_list.append(out)
        deltas = np.concatenate(preds_list, axis=0)
        abs_preds = deltas + split.last_vals[:, None, :]
        return abs_preds[:, :, 0], abs_preds[:, :, 1]

    def save(self, path: Path) -> None:
        """Сохраняет веса PyTorch модели и параметры."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "params": self.params,
                "state_dict": self.model.state_dict(),
                "train_info": self.train_info,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> GRUForecaster:
        """Загружает сохранённую модель GRU с диска."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        params: dict[str, Any] = payload["params"]
        inst = cls(**params, device=device)
        inst.model.load_state_dict(payload["state_dict"])
        inst.train_info = payload["train_info"]
        return inst

"""Lightweight PyTorch MLP predicting threshold-ladder survival probabilities for ensemble diversity."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import DEFAULT_DELTAS, BaseLadderModel, enforce_monotone_survival


class _ThresholdLadderNet(nn.Module):
    """Multi-output MLP mapping standardized features to threshold-exceedance logits."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = h
        layers.append(nn.Linear(in_features, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LadderMLPModel(BaseLadderModel):
    """PyTorch MLP predicting P(Delta >= k) across all rungs simultaneously.

    Trained with binary cross-entropy across every threshold rung plus a differentiable
    monotonicity penalty discouraging inversions S(k_{j+1}) > S(k_j). Supports a
    chronological validation split with early stopping and learning-rate scheduling.
    """

    source_name = "nn_mlp"

    def __init__(
        self,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        epochs: int = 80,
        batch_size: int = 64,
        monotonicity_penalty: float = 2.0,
        val_fraction: float = 0.15,
        patience: int = 12,
        min_delta: float = 1e-4,
        use_lr_scheduler: bool = True,
        random_state: int = 42,
        device: str | None = None,
    ) -> None:
        super().__init__(deltas=deltas)
        if not (0.0 <= val_fraction < 0.5):
            raise ValueError("val_fraction must be in [0.0, 0.5)")
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.hidden_dims = hidden_dims
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.monotonicity_penalty = float(monotonicity_penalty)
        self.val_fraction = float(val_fraction)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.use_lr_scheduler = bool(use_lr_scheduler)
        self.random_state = int(random_state)
        self.device = torch.device(device or "cpu")

        self._model: _ThresholdLadderNet | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._is_fitted = False
        self.best_epoch_: int = 0
        self.best_val_loss_: float | None = None
        self.train_history_: list[dict[str, float]] = []

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self._feat_mean is not None and self._feat_std is not None
        return (X - self._feat_mean) / self._feat_std

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        bce: nn.BCEWithLogitsLoss,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if weights is not None:
            per_elem = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            per_row = torch.mean(per_elem, dim=1)
            loss = torch.sum(per_row * weights) / torch.clamp(torch.sum(weights), min=1e-8)
        else:
            loss = bce(logits, targets)
        if self.monotonicity_penalty > 0.0 and logits.shape[1] > 1:
            probs = torch.sigmoid(logits)
            # Penalize upward violations where P(Delta >= k_{j+1}) > P(Delta >= k_j)
            violations = torch.relu(probs[:, 1:] - probs[:, :-1])
            loss = loss + self.monotonicity_penalty * torch.mean(violations.pow(2))
        return loss

    def fit(
        self,
        X: np.ndarray,
        y_deltas: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LadderMLPModel:
        """Fit the PyTorch MLP on feature matrix X (N, D) and realized deltas y_deltas (N,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X and y_deltas must have the same number of samples")
        w_arr = (
            np.asarray(sample_weight, dtype=np.float32)
            if sample_weight is not None
            else np.ones(X_arr.shape[0], dtype=np.float32)
        )
        if len(w_arr) != X_arr.shape[0]:
            raise ValueError("sample_weight must have the same length as X")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        n_samples = X_arr.shape[0]
        n_val = int(round(n_samples * self.val_fraction)) if self.val_fraction > 0.0 else 0
        use_val = n_val >= 8 and (n_samples - n_val) >= 16

        if use_val:
            split_idx = n_samples - n_val
            X_tr_raw, y_tr_raw, w_tr = X_arr[:split_idx], y_arr[:split_idx], w_arr[:split_idx]
            X_val_raw, y_val_raw = X_arr[split_idx:], y_arr[split_idx:]
        else:
            X_tr_raw, y_tr_raw, w_tr = X_arr, y_arr, w_arr
            X_val_raw, y_val_raw = None, None

        # Fit standardization strictly on the training split to prevent leakage
        self._feat_mean = np.mean(X_tr_raw, axis=0)
        raw_std = np.std(X_tr_raw, axis=0)
        self._feat_std = np.where(raw_std > 1e-8, raw_std, 1.0)

        X_tr_norm = self._standardize(X_tr_raw).astype(np.float32)
        y_tr_targets = (y_tr_raw[:, np.newaxis] >= self._deltas_array[np.newaxis, :]).astype(
            np.float32
        )

        self._model = _ThresholdLadderNet(
            input_dim=X_tr_norm.shape[1],
            output_dim=len(self.deltas),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        dataset = TensorDataset(
            torch.from_numpy(X_tr_norm),
            torch.from_numpy(y_tr_targets),
            torch.from_numpy(w_tr),
        )
        loader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

        optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        plateau_scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        cosine_scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
        if self.use_lr_scheduler:
            if use_val:
                plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=max(2, self.patience // 3),
                    min_lr=1e-5,
                )
            else:
                cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, self.epochs),
                    eta_min=1e-5,
                )

        bce = nn.BCEWithLogitsLoss()

        x_val_t: torch.Tensor | None = None
        y_val_t: torch.Tensor | None = None
        if use_val and X_val_raw is not None and y_val_raw is not None:
            X_val_norm = self._standardize(X_val_raw).astype(np.float32)
            y_val_targets = (
                y_val_raw[:, np.newaxis] >= self._deltas_array[np.newaxis, :]
            ).astype(np.float32)
            x_val_t = torch.from_numpy(X_val_norm).to(self.device)
            y_val_t = torch.from_numpy(y_val_targets).to(self.device)

        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        best_epoch = 0
        no_improve = 0
        self.train_history_ = []

        for epoch in range(1, self.epochs + 1):
            self._model.train()
            epoch_train_loss = 0.0
            n_batches = 0
            for xb, yb, wb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                wb = wb.to(self.device)
                optimizer.zero_grad()
                logits = self._model(xb)
                loss = self._compute_loss(logits, yb, bce, weights=wb)
                loss.backward()
                optimizer.step()
                epoch_train_loss += float(loss.item())
                n_batches += 1

            mean_train_loss = epoch_train_loss / max(1, n_batches)
            record: dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": mean_train_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }

            if use_val and x_val_t is not None and y_val_t is not None:
                self._model.eval()
                with torch.no_grad():
                    val_logits = self._model(x_val_t)
                    val_loss = float(self._compute_loss(val_logits, y_val_t, bce).item())
                record["val_loss"] = val_loss
                if plateau_scheduler is not None:
                    plateau_scheduler.step(val_loss)

                if val_loss < best_val_loss - self.min_delta:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self._model.state_dict())
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        self.train_history_.append(record)
                        break
            elif cosine_scheduler is not None:
                cosine_scheduler.step()

            self.train_history_.append(record)

        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_epoch_ = best_epoch
            self.best_val_loss_ = best_val_loss
        else:
            self.best_epoch_ = len(self.train_history_)
            self.best_val_loss_ = None

        self._model.eval()
        self._is_fitted = True
        return self

    def predict_raw_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict raw (pre-PAVA) survival probabilities of shape (N, M)."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError("LadderMLPModel must be fitted before calling predict")
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        X_norm = self._standardize(X_arr).astype(np.float32)

        self._model.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X_norm).to(self.device)
            logits = self._model(tensor_x)
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
        return np.clip(probs, 0.0, 1.0)

    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict monotone-projected survival probabilities P(Delta >= k) of shape (N, M)."""
        return enforce_monotone_survival(self.predict_raw_survival(X))

    def state_bundle(self) -> dict[str, Any]:
        """Serialize model weights, normalization stats, and architecture config for persistence."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError("LadderMLPModel must be fitted before calling state_bundle")
        assert self._feat_mean is not None and self._feat_std is not None
        return {
            "deltas": list(self.deltas),
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "monotonicity_penalty": self.monotonicity_penalty,
            "val_fraction": self.val_fraction,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "use_lr_scheduler": self.use_lr_scheduler,
            "random_state": self.random_state,
            "input_dim": int(len(self._feat_mean)),
            "feat_mean": self._feat_mean.tolist(),
            "feat_std": self._feat_std.tolist(),
            "best_epoch": self.best_epoch_,
            "best_val_loss": self.best_val_loss_,
            "state_dict": self._model.state_dict(),
        }

    @classmethod
    def from_state_bundle(cls, bundle: dict[str, Any], device: str | None = None) -> LadderMLPModel:
        """Reconstruct a fitted LadderMLPModel from a serialized state_bundle dict."""
        model = cls(
            deltas=bundle["deltas"],
            hidden_dims=tuple(int(h) for h in bundle["hidden_dims"]),
            dropout=float(bundle.get("dropout", 0.15)),
            lr=float(bundle.get("lr", 1e-3)),
            weight_decay=float(bundle.get("weight_decay", 1e-3)),
            epochs=int(bundle.get("epochs", 80)),
            batch_size=int(bundle.get("batch_size", 64)),
            monotonicity_penalty=float(bundle.get("monotonicity_penalty", 2.0)),
            val_fraction=float(bundle.get("val_fraction", 0.15)),
            patience=int(bundle.get("patience", 12)),
            min_delta=float(bundle.get("min_delta", 1e-4)),
            use_lr_scheduler=bool(bundle.get("use_lr_scheduler", True)),
            random_state=int(bundle.get("random_state", 42)),
            device=device,
        )
        model._feat_mean = np.asarray(bundle["feat_mean"], dtype=np.float64)
        model._feat_std = np.asarray(bundle["feat_std"], dtype=np.float64)
        net = _ThresholdLadderNet(
            input_dim=int(bundle["input_dim"]),
            output_dim=len(model.deltas),
            hidden_dims=model.hidden_dims,
            dropout=model.dropout,
        ).to(model.device)
        net.load_state_dict(bundle["state_dict"])
        net.eval()
        model._model = net
        model.best_epoch_ = int(bundle.get("best_epoch", 0))
        model.best_val_loss_ = (
            float(bundle["best_val_loss"]) if bundle.get("best_val_loss") is not None else None
        )
        model._is_fitted = True
        return model

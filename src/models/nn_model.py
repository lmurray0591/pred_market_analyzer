"""Lightweight PyTorch MLP predicting threshold-ladder survival probabilities for ensemble diversity."""

from __future__ import annotations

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
    monotonicity penalty discouraging inversions S(k_{j+1}) > S(k_j). Provides structural
    architectural diversity when blended with gradient-boosted trees in LogOddsEnsemble.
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
        random_state: int = 42,
        device: str | None = None,
    ) -> None:
        super().__init__(deltas=deltas)
        self.hidden_dims = hidden_dims
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.monotonicity_penalty = float(monotonicity_penalty)
        self.random_state = int(random_state)
        self.device = torch.device(device or "cpu")

        self._model: _ThresholdLadderNet | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._is_fitted = False

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self._feat_mean is not None and self._feat_std is not None
        return (X - self._feat_mean) / self._feat_std

    def fit(self, X: np.ndarray, y_deltas: np.ndarray) -> LadderMLPModel:
        """Fit the PyTorch MLP on feature matrix X (N, D) and realized deltas y_deltas (N,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X and y_deltas must have the same number of samples")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self._feat_mean = np.mean(X_arr, axis=0)
        raw_std = np.std(X_arr, axis=0)
        self._feat_std = np.where(raw_std > 1e-8, raw_std, 1.0)
        X_norm = self._standardize(X_arr).astype(np.float32)

        y_targets = (y_arr[:, np.newaxis] >= self._deltas_array[np.newaxis, :]).astype(np.float32)

        self._model = _ThresholdLadderNet(
            input_dim=X_norm.shape[1],
            output_dim=len(self.deltas),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        dataset = TensorDataset(torch.from_numpy(X_norm), torch.from_numpy(y_targets))
        loader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

        optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        bce = nn.BCEWithLogitsLoss()

        self._model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self._model(xb)
                loss = bce(logits, yb)

                if self.monotonicity_penalty > 0.0 and logits.shape[1] > 1:
                    probs = torch.sigmoid(logits)
                    # Penalize upward violations where P(Delta >= k_{j+1}) > P(Delta >= k_j)
                    violations = torch.relu(probs[:, 1:] - probs[:, :-1])
                    loss = loss + self.monotonicity_penalty * torch.mean(violations.pow(2))

                loss.backward()
                optimizer.step()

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

"""Distributional Ladder XGBoost model: N independent binary classifiers for P(Delta >= k)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit, logit
from xgboost import XGBClassifier

from src.models.base import DEFAULT_DELTAS, BaseLadderModel, enforce_monotone_survival


@dataclass
class _ConstantProbEstimator:
    """Laplace-smoothed fallback when an extreme tail rung has only one class in training."""

    prob: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        p = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack((1.0 - p, p))


class LadderXGBModel(BaseLadderModel):
    """Trains one binary XGBoost classifier per discrete delta rung k in `deltas`.

    For each threshold delta k, the binary label is y_k = 1{Delta >= k}. Because each
    rung classifier is learned independently without imposing parametric symmetry, the
    reconstructed survival curve captures skewed, non-Gaussian tails (such as daytime
    solar heating bursts or jump regimes).
    """

    source_name = "ladder_xgb"

    def __init__(
        self,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        xgb_params: dict[str, Any] | None = None,
        temperature: float = 1.0,
        laplace_alpha: float = 0.5,
        random_state: int = 42,
    ) -> None:
        super().__init__(deltas=deltas)
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self.temperature = float(temperature)
        self.laplace_alpha = float(laplace_alpha)
        self.random_state = int(random_state)

        default_params: dict[str, Any] = {
            "n_estimators": 120,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5.0,
            "reg_lambda": 2.0,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_jobs": 1,
            "tree_method": "hist",
        }
        if xgb_params:
            default_params.update(xgb_params)
        self.xgb_params = default_params
        self._estimators: dict[float, XGBClassifier | _ConstantProbEstimator] = {}
        self._is_fitted = False

    def fit(self, X: np.ndarray, y_deltas: np.ndarray) -> LadderXGBModel:
        """Fit N independent binary XGBoost classifiers, one per threshold rung k."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X and y_deltas must have the same number of samples")

        self._estimators.clear()
        for idx, k in enumerate(self.deltas):
            y_bin = (y_arr >= k).astype(np.int32)
            pos_count = int(np.sum(y_bin))
            n = len(y_bin)

            if pos_count == 0 or pos_count == n:
                smoothed = (pos_count + self.laplace_alpha) / (n + 2.0 * self.laplace_alpha)
                self._estimators[k] = _ConstantProbEstimator(prob=float(smoothed))
                continue

            params = dict(self.xgb_params)
            params["random_state"] = self.random_state + idx
            clf = XGBClassifier(**params)
            clf.fit(X_arr, y_bin)
            self._estimators[k] = clf

        self._is_fitted = True
        return self

    def predict_raw_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict raw (pre-PAVA) per-rung survival probabilities of shape (N, M)."""
        if not self._is_fitted:
            raise RuntimeError("LadderXGBModel must be fitted before calling predict")
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = X_arr.shape[0]
        raw = np.empty((n, len(self.deltas)), dtype=np.float64)

        for col, k in enumerate(self.deltas):
            est = self._estimators[k]
            probs = est.predict_proba(X_arr)[:, 1]
            if self.temperature != 1.0:
                clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
                probs = expit(logit(clipped) / self.temperature)
            raw[:, col] = probs
        return np.clip(raw, 0.0, 1.0)

    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict monotone-projected survival probabilities P(Delta >= k) of shape (N, M)."""
        return enforce_monotone_survival(self.predict_raw_survival(X))

    @property
    def estimators(self) -> dict[float, XGBClassifier | _ConstantProbEstimator]:
        """Expose per-rung fitted estimators for feature-importance inspection."""
        return dict(self._estimators)

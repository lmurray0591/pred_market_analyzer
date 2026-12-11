"""Distributional Ladder XGBoost model: N independent binary classifiers for P(Delta >= k)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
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
        self.oof_calibration_loss_: float | None = None

    def fit(
        self,
        X: np.ndarray,
        y_deltas: np.ndarray,
        calibrate_temperature: bool = False,
        calibration_splits: int = 5,
        calibration_objective: str = "log_loss",
        sample_weight: np.ndarray | None = None,
    ) -> LadderXGBModel:
        """Fit N independent binary XGBoost classifiers, one per threshold rung k.

        When `calibrate_temperature=True`, also runs contiguous out-of-fold temperature
        scaling before fitting the final full-data estimators.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X and y_deltas must have the same number of samples")
        w_arr: np.ndarray | None = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=np.float64)
            if len(w_arr) != X_arr.shape[0]:
                raise ValueError("sample_weight must have the same length as X")

        if calibrate_temperature:
            self.calibrate_temperature(
                X_arr,
                y_arr,
                n_splits=calibration_splits,
                objective=calibration_objective,
                sample_weight=w_arr,
            )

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
            clf.fit(X_arr, y_bin, sample_weight=w_arr)
            self._estimators[k] = clf

        self._is_fitted = True
        return self

    def calibrate_temperature_from_oof(
        self,
        raw_oof_survival: np.ndarray,
        y_deltas: np.ndarray,
        objective: str = "log_loss",
        min_temp: float = 0.25,
        max_temp: float = 4.0,
        eps: float = 1e-6,
    ) -> float:
        """Fit scalar logit temperature T > 0 on precomputed OOF survival probabilities."""
        if min_temp <= 0.0 or max_temp <= min_temp:
            raise ValueError("Require 0 < min_temp < max_temp")

        raw = np.atleast_2d(np.asarray(raw_oof_survival, dtype=np.float64))
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        if raw.shape != (len(y_arr), len(self.deltas)):
            raise ValueError(
                f"Shape mismatch: raw_oof_survival {raw.shape} vs "
                f"expected ({len(y_arr)}, {len(self.deltas)})"
            )

        targets = (y_arr[:, np.newaxis] >= self._deltas_array[np.newaxis, :]).astype(np.float64)
        raw_logits = logit(np.clip(raw, eps, 1.0 - eps))

        def _loss(temp: float) -> float:
            cal = np.clip(expit(raw_logits / temp), eps, 1.0 - eps)
            if objective == "log_loss":
                return float(
                    -np.mean(targets * np.log(cal) + (1.0 - targets) * np.log(1.0 - cal))
                )
            if objective == "brier":
                return float(np.mean((cal - targets) ** 2))
            raise ValueError(f"Unsupported objective '{objective}'; use 'log_loss' or 'brier'")

        res = minimize_scalar(_loss, bounds=(min_temp, max_temp), method="bounded")
        best_temp = float(res.x) if res.success and np.isfinite(res.x) else 1.0
        self.temperature = best_temp
        self.oof_calibration_loss_ = float(res.fun)
        return best_temp

    def calibrate_temperature(
        self,
        X: np.ndarray,
        y_deltas: np.ndarray,
        n_splits: int = 5,
        objective: str = "log_loss",
        min_temp: float = 0.25,
        max_temp: float = 4.0,
        sample_weight: np.ndarray | None = None,
    ) -> float:
        """Estimate and set logit temperature via contiguous time-ordered out-of-fold CV."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_deltas, dtype=np.float64)
        n = X_arr.shape[0]
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if n < n_splits * 4:
            raise ValueError(
                f"Need at least {n_splits * 4} samples for {n_splits}-fold calibration"
            )

        # Contiguous blocks preserve temporal locality (avoiding adjacent-hour leakage)
        fold_indices = np.array_split(np.arange(n), n_splits)
        oof_raw = np.empty((n, len(self.deltas)), dtype=np.float64)

        for fold_idx in range(n_splits):
            val_idx = fold_indices[fold_idx]
            train_idx = np.concatenate([fold_indices[j] for j in range(n_splits) if j != fold_idx])
            fold_w = sample_weight[train_idx] if sample_weight is not None else None
            fold_model = LadderXGBModel(
                deltas=self.deltas,
                xgb_params=dict(self.xgb_params),
                temperature=1.0,
                laplace_alpha=self.laplace_alpha,
                random_state=self.random_state + 100 * fold_idx,
            )
            fold_model.fit(X_arr[train_idx], y_arr[train_idx], sample_weight=fold_w)
            oof_raw[val_idx] = fold_model.predict_raw_survival(X_arr[val_idx])

        return self.calibrate_temperature_from_oof(
            oof_raw,
            y_arr,
            objective=objective,
            min_temp=min_temp,
            max_temp=max_temp,
        )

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

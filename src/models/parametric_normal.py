"""Heteroscedastic parametric Gaussian N(mu(x), sigma(x)^2) baseline model.

Provides a smooth NGBoost-style parametric anchor alongside LadderXGBModel and LadderMLPModel:
- Stage 1 fits a boosted mean model mu(x).
- Stage 2 fits a boosted log-variance model log(sigma(x)^2) on out-of-fold squared residuals
  so predicted uncertainty does not collapse from in-sample overfitting.
- Stage 3 calibrates a scalar sigma_scale > 0 on out-of-fold Gaussian NLL (matching post-training
  sigma calibration for overconfident tree ensembles).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from xgboost import XGBRegressor

from src.models.base import DEFAULT_DELTAS, BaseLadderModel, enforce_monotone_survival


class HeteroscedasticNormalModel(BaseLadderModel):
    """Smooth heteroscedastic N(mu(x), (sigma_scale * sigma(x))^2) ladder model.

    Stabilizes sparse tail rungs (e.g., -4°F, +5°F) where independent binary classifiers
    observe very few positive examples.
    """

    source_name = "parametric_normal"

    def __init__(
        self,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        mean_xgb_params: dict[str, Any] | None = None,
        var_xgb_params: dict[str, Any] | None = None,
        continuity_correction: float = 0.5,
        min_std: float = 0.35,
        max_std: float = 6.0,
        oof_splits: int = 4,
        random_state: int = 42,
    ) -> None:
        super().__init__(deltas=deltas)
        if min_std <= 0.0 or max_std <= min_std:
            raise ValueError("Require 0 < min_std < max_std")
        self.continuity_correction = float(continuity_correction)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.oof_splits = max(2, int(oof_splits))
        self.random_state = int(random_state)

        base_mean: dict[str, Any] = {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "n_jobs": 1,
            "tree_method": "hist",
        }
        if mean_xgb_params:
            base_mean.update(mean_xgb_params)
        self.mean_xgb_params = base_mean

        base_var: dict[str, Any] = {
            "n_estimators": 60,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 4.0,
            "n_jobs": 1,
            "tree_method": "hist",
        }
        if var_xgb_params:
            base_var.update(var_xgb_params)
        self.var_xgb_params = base_var

        self._mean_model: XGBRegressor | None = None
        self._log_var_model: XGBRegressor | None = None
        self.sigma_scale_: float = 1.0
        self.oof_nll_: float | None = None
        self._is_fitted = False

    def fit(
        self,
        X: np.ndarray,
        y_deltas: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> HeteroscedasticNormalModel:
        """Fit mean model, OOF-residual log-variance model, and post-training sigma scale."""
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

        n = X_arr.shape[0]
        n_splits = min(self.oof_splits, max(2, n // 15))
        fold_indices = np.array_split(np.arange(n), n_splits)

        # Stage 1: Contiguous OOF mean predictions so residuals reflect true generalization error
        oof_mu = np.empty(n, dtype=np.float64)
        for fold_idx in range(n_splits):
            val_idx = fold_indices[fold_idx]
            train_idx = np.concatenate(
                [fold_indices[j] for j in range(n_splits) if j != fold_idx]
            )
            m_params = dict(self.mean_xgb_params)
            m_params["random_state"] = self.random_state + fold_idx
            reg = XGBRegressor(**m_params)
            reg.fit(
                X_arr[train_idx],
                y_arr[train_idx],
                sample_weight=w_arr[train_idx] if w_arr is not None else None,
            )
            oof_mu[val_idx] = reg.predict(X_arr[val_idx])

        # Stage 2: OOF log-variance predictions for post-training sigma calibration
        log_sq_resid = np.log(np.maximum((y_arr - oof_mu) ** 2, self.min_std**2))
        oof_sigma = np.empty(n, dtype=np.float64)
        for fold_idx in range(n_splits):
            val_idx = fold_indices[fold_idx]
            train_idx = np.concatenate(
                [fold_indices[j] for j in range(n_splits) if j != fold_idx]
            )
            v_params = dict(self.var_xgb_params)
            v_params["random_state"] = self.random_state + 100 + fold_idx
            v_reg = XGBRegressor(**v_params)
            v_reg.fit(
                X_arr[train_idx],
                log_sq_resid[train_idx],
                sample_weight=w_arr[train_idx] if w_arr is not None else None,
            )
            raw_sig = np.exp(0.5 * v_reg.predict(X_arr[val_idx]))
            oof_sigma[val_idx] = np.clip(raw_sig, self.min_std, self.max_std)

        # Stage 3: Calibrate scalar sigma_scale > 0 on OOF Gaussian negative log-likelihood
        def _gaussian_nll(scale: float) -> float:
            s = np.clip(oof_sigma * scale, self.min_std, self.max_std * 2.0)
            return float(np.mean(np.log(s) + 0.5 * ((y_arr - oof_mu) / s) ** 2))

        res = minimize_scalar(_gaussian_nll, bounds=(0.5, 3.0), method="bounded")
        self.sigma_scale_ = float(res.x) if res.success and np.isfinite(res.x) else 1.0
        self.oof_nll_ = float(res.fun)

        # Fit final full-data mean and log-variance models
        m_final = dict(self.mean_xgb_params)
        m_final["random_state"] = self.random_state
        self._mean_model = XGBRegressor(**m_final).fit(X_arr, y_arr, sample_weight=w_arr)

        v_final = dict(self.var_xgb_params)
        v_final["random_state"] = self.random_state + 100
        self._log_var_model = XGBRegressor(**v_final).fit(X_arr, log_sq_resid, sample_weight=w_arr)

        self._is_fitted = True
        return self

    def predict_mean_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict calibrated (mu, sigma) arrays of shape (N,) for feature matrix X."""
        if not self._is_fitted or self._mean_model is None or self._log_var_model is None:
            raise RuntimeError("HeteroscedasticNormalModel must be fitted before calling predict")
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        mu = np.asarray(self._mean_model.predict(X_arr), dtype=np.float64)
        raw_sigma = np.exp(0.5 * np.asarray(self._log_var_model.predict(X_arr), dtype=np.float64))
        sigma = np.clip(raw_sigma * self.sigma_scale_, self.min_std, self.max_std * 2.0)
        return mu, sigma

    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict monotone survival probabilities P(Delta >= k) of shape (N, M)."""
        mu, sigma = self.predict_mean_std(X)
        d = self._deltas_array[np.newaxis, :]
        z = (d - self.continuity_correction - mu[:, np.newaxis]) / sigma[:, np.newaxis]
        return enforce_monotone_survival(np.clip(norm.sf(z), 0.0, 1.0))

"""Base interfaces and mathematical primitives for discrete threshold-ladder distributions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime

import numpy as np

from src.schemas import ForecastDistribution

DEFAULT_DELTAS: tuple[float, ...] = (
    -6.0,
    -5.0,
    -4.0,
    -3.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
)


def _pava_non_increasing_1d(y: np.ndarray) -> np.ndarray:
    """L2-optimal isotonic regression enforcing y[0] >= y[1] >= ... >= y[M-1].

    Uses the Pool Adjacent Violators Algorithm (PAVA) in O(M) time.
    """
    n = len(y)
    if n <= 1:
        return np.clip(y.astype(np.float64, copy=True), 0.0, 1.0)

    # Blocks represented as [value_sum, count]
    blocks: list[list[float]] = []
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean < curr_mean:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break

    out = np.empty(n, dtype=np.float64)
    idx = 0
    for total, count in blocks:
        c = int(count)
        out[idx : idx + c] = total / count
        idx += c
    return np.clip(out, 0.0, 1.0)


def enforce_monotone_survival(survival_probs: np.ndarray) -> np.ndarray:
    """Project raw exceedance probabilities P(Delta >= k) onto the monotone non-increasing cone.

    Supports both 1D arrays of shape (M,) and 2D batch arrays of shape (N, M).
    """
    arr = np.asarray(survival_probs, dtype=np.float64)
    if arr.ndim == 1:
        return _pava_non_increasing_1d(arr)
    if arr.ndim == 2:
        out = np.empty_like(arr, dtype=np.float64)
        for i in range(arr.shape[0]):
            out[i] = _pava_non_increasing_1d(arr[i])
        return out
    raise ValueError(f"Expected 1D or 2D survival probability array, got shape {arr.shape}")


def survival_to_pmf(survival_probs: np.ndarray, enforce_monotone: bool = True) -> np.ndarray:
    """Convert survival curve S(k_j) = P(Delta >= k_j) of length M into an (M+1)-bin PMF.

    Bins partition the real line into M + 1 mutually exclusive states:
      - bin 0: Delta < k_0                  -> mass = 1 - S(k_0)
      - bin i (1..M-1): k_{i-1} <= Delta < k_i -> mass = S(k_{i-1}) - S(k_i)
      - bin M: Delta >= k_{M-1}             -> mass = S(k_{M-1})
    """
    s = np.asarray(survival_probs, dtype=np.float64)
    if enforce_monotone:
        s = enforce_monotone_survival(s)
    else:
        s = np.clip(s, 0.0, 1.0)

    is_1d = s.ndim == 1
    if is_1d:
        s = s[np.newaxis, :]
    elif s.ndim != 2:
        raise ValueError(f"Expected 1D or 2D survival array, got shape {s.shape}")

    n, m = s.shape
    pmf = np.empty((n, m + 1), dtype=np.float64)
    pmf[:, 0] = 1.0 - s[:, 0]
    if m > 1:
        pmf[:, 1:m] = s[:, :-1] - s[:, 1:]
    pmf[:, m] = s[:, -1]

    # Guard against tiny negative floating-point noise and renormalize cleanly.
    pmf = np.clip(pmf, 0.0, 1.0)
    row_sums = pmf.sum(axis=1, keepdims=True)
    pmf = np.where(row_sums > 0.0, pmf / row_sums, 1.0 / (m + 1))

    return pmf[0] if is_1d else pmf


def pmf_to_survival(pmf_probs: np.ndarray) -> np.ndarray:
    """Convert an (M+1)-bin discrete PMF back into M survival probabilities P(Delta >= k_j)."""
    p = np.asarray(pmf_probs, dtype=np.float64)
    is_1d = p.ndim == 1
    if is_1d:
        p = p[np.newaxis, :]
    elif p.ndim != 2:
        raise ValueError(f"Expected 1D or 2D PMF array, got shape {p.shape}")
    if p.shape[1] < 2:
        raise ValueError("PMF must have at least 2 bins")

    # S(k_j) = sum_{b = j+1}^{M} p[b]
    rev_cumsum = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
    survival = np.clip(rev_cumsum[:, 1:], 0.0, 1.0)
    return survival[0] if is_1d else survival


def bin_representatives(deltas: np.ndarray) -> np.ndarray:
    """Representative discrete value for each of the M+1 PMF bins defined by sorted deltas.

    For unit-spaced integer deltas [-4, -3, ..., +5], bins correspond to:
      bin 0: -5 (i.e. k_0 - left_step)
      bin 1: -4 (k_0)
      ...
      bin M: +5 (k_{M-1})
    """
    d = np.asarray(deltas, dtype=np.float64)
    if d.ndim != 1 or len(d) < 1:
        raise ValueError("deltas must be a non-empty 1D array")
    left_step = float(d[1] - d[0]) if len(d) > 1 else 1.0
    return np.concatenate(([d[0] - left_step], d))


class BaseLadderModel(ABC):
    """Abstract base class for probabilistic threshold-ladder forecasting models."""

    source_name: str = "base_ladder"

    def __init__(self, deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS) -> None:
        arr = np.asarray(deltas, dtype=np.float64)
        if arr.ndim != 1 or len(arr) == 0 or np.any(np.diff(arr) <= 0):
            raise ValueError("deltas must be a non-empty strictly increasing sequence")
        self.deltas = tuple(float(k) for k in arr)
        self._deltas_array = arr

    @abstractmethod
    def fit(self, X: np.ndarray, y_deltas: np.ndarray) -> BaseLadderModel:
        """Fit the model to feature matrix X (N, D) and realized deltas y_deltas (N,)."""

    @abstractmethod
    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        """Predict monotone survival probabilities P(Delta >= k) of shape (N, M)."""

    def predict_pmf(self, X: np.ndarray) -> np.ndarray:
        """Predict normalized (N, M+1) discrete PMF across ladder bins."""
        return survival_to_pmf(self.predict_survival(X), enforce_monotone=True)

    def predict_distribution(
        self,
        X_row: np.ndarray,
        event_id: str,
        reference_value: float = 0.0,
        generated_at: datetime | None = None,
    ) -> ForecastDistribution:
        """Produce a validated ForecastDistribution for a single feature observation."""
        x_2d = np.atleast_2d(np.asarray(X_row, dtype=np.float64))
        if x_2d.shape[0] != 1:
            raise ValueError(f"predict_distribution expects a single observation, got {x_2d.shape[0]}")
        survival = enforce_monotone_survival(self.predict_survival(x_2d)[0])
        pmf = survival_to_pmf(survival, enforce_monotone=False)
        return ForecastDistribution(
            event_id=event_id,
            source=self.source_name,
            reference_value=reference_value,
            deltas=list(self.deltas),
            survival_probs=survival.tolist(),
            pmf_probs=pmf.tolist(),
            generated_at=generated_at or datetime.now(UTC),
        )

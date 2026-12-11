"""Log-odds (logarithmic opinion pool) ensemble and probabilistic calibration metrics.

Combines independent threshold-ladder distributions in log-probability space:

    log P_blend(x) = w_1 * log P_ladder(x) + w_2 * log P_nn(x) + w_3 * log P_benchmark(x) - log Z

where x indexes the mutually exclusive discrete ladder outcome bins and Z normalizes the
resulting PMF to sum to 1. Re-accumulating the normalized PMF recovers a strictly monotone
survival curve P_blend(Delta >= k) across every rung k.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import pearsonr, spearmanr

from src.models.base import (
    bin_representatives,
    enforce_monotone_survival,
    pmf_to_survival,
    survival_to_pmf,
)
from src.schemas import CalibrationMetrics, ForecastDistribution

DEFAULT_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "ladder": 0.375,
    "nn": 0.500,
    "benchmark": 0.115,
}


class LogOddsEnsemble:
    """Logarithmic opinion pool blending discrete threshold-ladder distributions.

    Blends in log-probability space over the (M + 1) mutually exclusive ladder outcome bins,
    providing a multiplicative "veto" effect when any component assigns very low probability
    to a tail outcome while strictly preserving normalization and survival monotonicity.
    """

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        eps: float = 1e-6,
        regime_weights: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        resolved = self._validate_weights(
            DEFAULT_ENSEMBLE_WEIGHTS if weights is None else weights
        )
        if not (0.0 < eps < 0.1):
            raise ValueError("eps must be in (0, 0.1)")
        self.weights: dict[str, float] = resolved
        self.eps = float(eps)
        self.regime_weights: dict[str, dict[str, float]] = {}
        if regime_weights:
            for regime_name, w_map in regime_weights.items():
                self.regime_weights[str(regime_name)] = self._validate_weights(w_map)

    @staticmethod
    def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
        resolved = {str(k): float(v) for k, v in weights.items()}
        if not resolved:
            raise ValueError("Ensemble weights mapping must not be empty")
        if any(w < 0.0 for w in resolved.values()):
            raise ValueError("All ensemble weights must be non-negative")
        if sum(resolved.values()) <= 0.0:
            raise ValueError("Sum of ensemble weights must be strictly positive")
        return resolved

    def weights_for_regime(self, regime: str | None = None) -> dict[str, float]:
        """Return active weight mapping for `regime`, falling back to global `self.weights`."""
        if regime is not None and regime in self.regime_weights:
            return dict(self.regime_weights[regime])
        return dict(self.weights)

    def _blend_pmfs_with_weights(
        self,
        component_pmfs: Mapping[str, np.ndarray],
        active_weights: Mapping[str, float],
    ) -> np.ndarray:
        missing = [name for name in active_weights if name not in component_pmfs]
        if missing:
            raise KeyError(f"Missing component distributions for ensemble weights: {missing}")

        weighted_log_p: np.ndarray | None = None
        for name, weight in active_weights.items():
            if weight == 0.0:
                continue
            pmf = np.asarray(component_pmfs[name], dtype=np.float64)
            clipped = np.clip(pmf, self.eps, 1.0)
            clipped = clipped / np.sum(clipped, axis=-1, keepdims=True)
            term = weight * np.log(clipped)
            weighted_log_p = term if weighted_log_p is None else weighted_log_p + term

        if weighted_log_p is None:
            raise ValueError("No active components with positive weight")

        log_z = logsumexp(weighted_log_p, axis=-1, keepdims=True)
        blended_pmf = np.exp(weighted_log_p - log_z)
        # Re-normalize once more to eliminate 1e-16 floating-point drift
        blended_pmf = blended_pmf / np.sum(blended_pmf, axis=-1, keepdims=True)
        return blended_pmf

    def blend_pmfs(
        self,
        component_pmfs: Mapping[str, np.ndarray],
        regime: str | None = None,
        regimes: Sequence[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend (M+1)-bin PMF arrays (1D or 2D batch) using log-linear pooling with log-Z scaling.

        Optionally applies regime-conditional weights via either a single `regime` string or a
        per-sample `regimes` sequence matching the batch dimension.
        """
        if regimes is not None and self.regime_weights:
            regime_arr = np.asarray(regimes, dtype=object)
            sample_pmf = np.asarray(next(iter(component_pmfs.values())), dtype=np.float64)
            if sample_pmf.ndim != 2 or len(regime_arr) != sample_pmf.shape[0]:
                raise ValueError(
                    "Per-sample regimes requires 2D batch PMFs with matching row count"
                )
            out = np.empty_like(sample_pmf, dtype=np.float64)
            for label in dict.fromkeys(regime_arr.tolist()):
                mask = regime_arr == label
                sub = {
                    name: np.asarray(arr, dtype=np.float64)[mask]
                    for name, arr in component_pmfs.items()
                }
                out[mask] = self._blend_pmfs_with_weights(
                    sub, self.weights_for_regime(str(label))
                )
            return out

        return self._blend_pmfs_with_weights(component_pmfs, self.weights_for_regime(regime))

    def blend_survival_arrays(
        self,
        component_survivals: Mapping[str, np.ndarray],
        enforce_monotone: bool = True,
        regime: str | None = None,
        regimes: Sequence[str] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend survival arrays P(Delta >= k) of shape (M,) or (N, M).

        Returns:
            (blended_survival, blended_pmf) where blended_survival is guaranteed non-increasing
            and blended_pmf sums to 1.0 along the last axis.
        """
        component_pmfs = {
            name: survival_to_pmf(arr, enforce_monotone=enforce_monotone)
            for name, arr in component_survivals.items()
        }
        blended_pmf = self.blend_pmfs(component_pmfs, regime=regime, regimes=regimes)
        blended_survival = pmf_to_survival(blended_pmf)
        return blended_survival, blended_pmf

    def blend_distributions(
        self,
        distributions: Mapping[str, ForecastDistribution],
        source: str = "log_odds_ensemble",
        generated_at: datetime | None = None,
        regime: str | None = None,
    ) -> ForecastDistribution:
        """Blend validated ForecastDistribution objects sharing an event and delta ladder."""
        active_weights = self.weights_for_regime(regime)
        missing = [name for name in active_weights if name not in distributions]
        if missing:
            raise KeyError(f"Missing component ForecastDistributions: {missing}")

        first = next(iter(distributions.values()))
        for name, dist in distributions.items():
            if dist.event_id != first.event_id:
                raise ValueError(
                    f"Event ID mismatch: component '{name}' has '{dist.event_id}', "
                    f"expected '{first.event_id}'"
                )
            if len(dist.deltas) != len(first.deltas) or not np.allclose(
                dist.deltas, first.deltas, atol=1e-8
            ):
                raise ValueError(f"Delta grid mismatch for component '{name}'")
            if abs(dist.reference_value - first.reference_value) > 1e-6:
                raise ValueError(
                    f"Reference value mismatch for component '{name}': "
                    f"{dist.reference_value} != {first.reference_value}"
                )

        pmfs = {
            name: np.asarray(dist.pmf_probs, dtype=np.float64)
            for name, dist in distributions.items()
        }
        blended_pmf = self.blend_pmfs(pmfs, regime=regime)
        blended_survival = pmf_to_survival(blended_pmf)

        return ForecastDistribution(
            event_id=first.event_id,
            source=source,
            reference_value=first.reference_value,
            deltas=list(first.deltas),
            survival_probs=blended_survival.tolist(),
            pmf_probs=blended_pmf.tolist(),
            generated_at=generated_at or datetime.now(UTC),
            metadata={
                "weights": dict(active_weights),
                "regime": regime,
                "eps": self.eps,
            },
        )

    @staticmethod
    def blend_binary_log_odds(
        probabilities: Mapping[str, float],
        weights: Mapping[str, float],
        eps: float = 1e-6,
    ) -> float:
        """Two-outcome specialization of log-odds pooling for a single binary market.

        Equivalent to sigmoid(sum_m w_m * logit(p_m)).
        """
        total_logit = 0.0
        for name, weight in weights.items():
            if name not in probabilities:
                raise KeyError(f"Missing probability for '{name}'")
            p = float(np.clip(probabilities[name], eps, 1.0 - eps))
            total_logit += float(weight) * float(logit(p))
        return float(expit(total_logit))

    @classmethod
    def _optimize_weight_vector(
        cls,
        component_pmfs: Mapping[str, np.ndarray],
        names: list[str],
        deltas_arr: np.ndarray,
        y_arr: np.ndarray,
        objective: str,
        eps: float,
        max_weight: float,
    ) -> dict[str, float]:
        def _loss(w_vec: np.ndarray) -> float:
            if np.sum(w_vec) <= 1e-8:
                return 1e6
            ens = cls(weights=dict(zip(names, w_vec.tolist(), strict=True)), eps=eps)
            pmf = ens.blend_pmfs(component_pmfs)
            if objective == "crps":
                return crps_discrete(pmf, deltas_arr, y_arr)
            if objective == "brier":
                surv = pmf_to_survival(pmf)
                score, _ = brier_score(surv, deltas_arr, y_arr)
                return score
            if objective == "log_loss":
                return multiclass_log_loss(pmf, deltas_arr, y_arr, eps=eps)
            raise ValueError(
                f"Unsupported objective '{objective}'; use 'crps', 'brier', or 'log_loss'"
            )

        init = np.full(len(names), 1.0 / len(names), dtype=np.float64)
        bounds = [(0.0, max_weight) for _ in names]
        result = minimize(_loss, init, method="L-BFGS-B", bounds=bounds)
        best_weights = dict(zip(names, np.maximum(result.x, 0.0).tolist(), strict=True))
        if sum(best_weights.values()) <= 1e-8:
            best_weights = {name: 1.0 / len(names) for name in names}
        return best_weights

    @classmethod
    def fit_weights(
        cls,
        component_survivals: Mapping[str, np.ndarray],
        deltas: Sequence[float] | np.ndarray,
        realized_deltas: np.ndarray,
        objective: str = "crps",
        eps: float = 1e-6,
        max_weight: float = 2.0,
        regimes: Sequence[str] | np.ndarray | None = None,
        min_regime_samples: int = 20,
    ) -> LogOddsEnsemble:
        """Optimize ensemble weights (w_1, ..., w_K) on out-of-fold validation predictions.

        Note: weights are NOT forced to sum to 1, allowing the log-odds pool to simultaneously
        perform temperature calibration (matching the Substack's 0.375 + 0.50 + 0.115 = 0.99).
        When `regimes` is supplied (e.g., `"day"` / `"night"`), fits regime-conditional weight
        vectors in addition to the global fallback weights.
        """
        names = list(component_survivals.keys())
        if not names:
            raise ValueError("component_survivals must not be empty")

        component_pmfs = {
            name: survival_to_pmf(arr, enforce_monotone=True)
            for name, arr in component_survivals.items()
        }
        deltas_arr = np.asarray(deltas, dtype=np.float64)
        y_arr = np.asarray(realized_deltas, dtype=np.float64)

        global_weights = cls._optimize_weight_vector(
            component_pmfs=component_pmfs,
            names=names,
            deltas_arr=deltas_arr,
            y_arr=y_arr,
            objective=objective,
            eps=eps,
            max_weight=max_weight,
        )

        fitted_regimes: dict[str, dict[str, float]] = {}
        if regimes is not None:
            regime_arr = np.asarray(regimes, dtype=object)
            if len(regime_arr) != len(y_arr):
                raise ValueError(
                    f"regimes length ({len(regime_arr)}) must match realized_deltas ({len(y_arr)})"
                )
            for label in dict.fromkeys(regime_arr.tolist()):
                mask = regime_arr == label
                if int(np.sum(mask)) < min_regime_samples:
                    continue
                sub_pmfs = {name: pmf[mask] for name, pmf in component_pmfs.items()}
                fitted_regimes[str(label)] = cls._optimize_weight_vector(
                    component_pmfs=sub_pmfs,
                    names=names,
                    deltas_arr=deltas_arr,
                    y_arr=y_arr[mask],
                    objective=objective,
                    eps=eps,
                    max_weight=max_weight,
                )

        return cls(
            weights=global_weights,
            eps=eps,
            regime_weights=fitted_regimes or None,
        )


def brier_score(
    survival_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
) -> tuple[float, dict[float, float]]:
    """Compute mean and per-rung Brier score across the threshold ladder.

    For each rung k_j, target is I(realized_delta >= k_j):
        BS(k_j) = mean_i (S_i(k_j) - I(Delta_i >= k_j))^2
    """
    s = np.atleast_2d(np.asarray(survival_probs, dtype=np.float64))
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)
    if s.shape != (len(y), len(d)):
        raise ValueError(
            f"Shape mismatch: survival_probs {s.shape} vs expected ({len(y)}, {len(d)})"
        )

    targets = (y[:, np.newaxis] >= d[np.newaxis, :]).astype(np.float64)
    sq_err = (s - targets) ** 2
    per_rung = {float(k): float(err) for k, err in zip(d, np.mean(sq_err, axis=0), strict=True)}
    return float(np.mean(sq_err)), per_rung


def crps_discrete(
    pmf_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
) -> float:
    """Compute exact analytical Continuous Ranked Probability Score (CRPS) for a discrete PMF.

    Uses the strictly proper energy-score representation:
        CRPS(p, y) = E_p[|X - y|] - 0.5 * E_{p,p}[|X - X'|]
    which equals int_{-inf}^{inf} (F(x) - I(x >= y))^2 dx for any discrete support and real y.
    """
    p = np.atleast_2d(np.asarray(pmf_probs, dtype=np.float64))
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)
    if p.shape != (len(y), len(d) + 1):
        raise ValueError(
            f"Shape mismatch: pmf_probs {p.shape} vs expected ({len(y)}, {len(d) + 1})"
        )

    # Normalize defensively
    p = np.clip(p, 0.0, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)

    support = bin_representatives(d)  # shape (M + 1,)
    # Term 1: E[|X - y|] = sum_m p_{i,m} * |support_m - y_i|
    abs_obs_diff = np.abs(support[np.newaxis, :] - y[:, np.newaxis])
    term1 = np.sum(p * abs_obs_diff, axis=1)

    # Term 2: 0.5 * E[|X - X'|] = 0.5 * sum_{m,n} p_{i,m} * p_{i,n} * |support_m - support_n|
    pairwise_dist = np.abs(support[:, np.newaxis] - support[np.newaxis, :])
    term2 = 0.5 * np.einsum("im,mn,in->i", p, pairwise_dist, p)

    return float(np.mean(term1 - term2))


def multiclass_log_loss(
    pmf_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute mean negative log-likelihood across the (M + 1) discrete ladder outcome bins."""
    p = np.atleast_2d(np.asarray(pmf_probs, dtype=np.float64))
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)
    if p.shape != (len(y), len(d) + 1):
        raise ValueError(
            f"Shape mismatch: pmf_probs {p.shape} vs expected ({len(y)}, {len(d) + 1})"
        )

    # Map each realized delta y_i to its bin index:
    # bin 0: y < d[0], bin j: d[j-1] <= y < d[j], bin M: y >= d[-1]
    bin_indices = np.searchsorted(d, y, side="right")
    probs_true = np.clip(p[np.arange(len(y)), bin_indices], eps, 1.0)
    return float(-np.mean(np.log(probs_true)))


def edge_realized_correlation(
    perceived_edges: np.ndarray | Sequence[float],
    realized_returns: np.ndarray | Sequence[float],
) -> tuple[float | None, float | None]:
    """Compute Pearson and Spearman correlation between perceived edge and realized outcome return."""
    x = np.asarray(perceived_edges, dtype=np.float64)
    y = np.asarray(realized_returns, dtype=np.float64)
    if len(x) < 3 or len(x) != len(y):
        return None, None
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None, None
    p_res = pearsonr(x, y)
    s_res = spearmanr(x, y)
    p_val = float(p_res.statistic) if np.isfinite(p_res.statistic) else None
    s_val = float(s_res.statistic) if np.isfinite(s_res.statistic) else None
    return p_val, s_val


def evaluate_calibration(
    survival_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
    market_survival_probs: np.ndarray | None = None,
) -> CalibrationMetrics:
    """Evaluate Brier Score, CRPS, log-loss, and optional edge-vs-realized correlation."""
    s = enforce_monotone_survival(np.atleast_2d(np.asarray(survival_probs, dtype=np.float64)))
    pmf = survival_to_pmf(s, enforce_monotone=False)
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)

    mean_bs, per_rung_bs = brier_score(s, d, y)
    crps_val = crps_discrete(pmf, d, y)
    nll = multiclass_log_loss(pmf, d, y)

    pearson_corr: float | None = None
    spearman_corr: float | None = None
    if market_survival_probs is not None:
        mkt = np.atleast_2d(np.asarray(market_survival_probs, dtype=np.float64))
        if mkt.shape == s.shape:
            targets = (y[:, np.newaxis] >= d[np.newaxis, :]).astype(np.float64)
            perceived = (s - mkt).ravel()
            realized = (targets - mkt).ravel()
            pearson_corr, spearman_corr = edge_realized_correlation(perceived, realized)

    return CalibrationMetrics(
        n_samples=len(y),
        brier_score=mean_bs,
        per_rung_brier=per_rung_bs,
        crps=crps_val,
        log_loss=nll,
        edge_realized_corr_pearson=pearson_corr,
        edge_realized_corr_spearman=spearman_corr,
    )


def reliability_curve(
    survival_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
    n_bins: int = 10,
) -> dict[str, object]:
    """Compute binned reliability diagram stats and Expected Calibration Error (ECE)."""
    s = np.atleast_2d(np.asarray(survival_probs, dtype=np.float64))
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)
    if s.shape != (len(y), len(d)):
        raise ValueError(f"Shape mismatch: {s.shape} vs ({len(y)}, {len(d)})")

    targets = (y[:, np.newaxis] >= d[np.newaxis, :]).astype(np.float64).ravel()
    preds = np.clip(s.ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bins: list[dict[str, float | int]] = []
    ece = 0.0
    total = len(preds)
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (preds >= lo) & (preds <= hi if b == n_bins - 1 else preds < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(preds[mask]))
        emp_freq = float(np.mean(targets[mask]))
        ece += (cnt / total) * abs(mean_p - emp_freq)
        bins.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "count": cnt,
                "mean_pred": round(mean_p, 4),
                "empirical_freq": round(emp_freq, 4),
            }
        )

    return {"ece": round(float(ece), 6), "n_pairs": total, "bins": bins}


def randomized_pit_diagnostics(
    pmf_probs: np.ndarray,
    deltas: Sequence[float] | np.ndarray,
    realized_deltas: np.ndarray,
    n_bins: int = 10,
    seed: int = 42,
) -> dict[str, object]:
    """Compute Czado et al. (2009) randomized PIT histogram & dispersion diagnostics.

    For a well-calibrated discrete predictive PMF, randomized PIT values follow Uniform(0, 1)
    with mean ~0.50 and std ~0.2887 (1 / sqrt(12)).
    """
    p = np.atleast_2d(np.asarray(pmf_probs, dtype=np.float64))
    d = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(realized_deltas, dtype=np.float64)
    if p.shape != (len(y), len(d) + 1):
        raise ValueError(f"Shape mismatch: {p.shape} vs ({len(y)}, {len(d) + 1})")

    p = np.clip(p, 0.0, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    cdf = np.cumsum(p, axis=1)
    bin_idx = np.searchsorted(d, y, side="right")

    rows = np.arange(len(y))
    upper = cdf[rows, bin_idx]
    lower = np.where(bin_idx > 0, cdf[rows, np.maximum(bin_idx - 1, 0)], 0.0)

    rng = np.random.default_rng(seed)
    pit = lower + rng.uniform(0.0, 1.0, size=len(y)) * np.maximum(upper - lower, 0.0)

    hist_counts, _ = np.histogram(pit, bins=np.linspace(0.0, 1.0, n_bins + 1))
    hist_probs = hist_counts / max(1, len(y))
    expected_prob = 1.0 / n_bins
    uniformity_l1 = float(np.sum(np.abs(hist_probs - expected_prob)))

    pit_mean = float(np.mean(pit))
    pit_std = float(np.std(pit))
    ideal_std = 1.0 / np.sqrt(12.0)

    if abs(pit_mean - 0.5) > 0.08:
        status = "biased"
    elif pit_std > ideal_std + 0.04:
        status = "underdispersed"
    elif pit_std < ideal_std - 0.04:
        status = "overdispersed"
    else:
        status = "well_calibrated"

    return {
        "pit_mean": round(pit_mean, 4),
        "pit_std": round(pit_std, 4),
        "ideal_std": round(float(ideal_std), 4),
        "uniformity_l1_error": round(uniformity_l1, 4),
        "status": status,
        "hist_counts": [int(c) for c in hist_counts.tolist()],
    }

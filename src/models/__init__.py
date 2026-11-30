"""Probabilistic forecasting pipeline: Ladder XGB, PyTorch MLP, Benchmark Feeds, and Log-Odds Ensemble."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.models.base import (
    DEFAULT_DELTAS,
    BaseLadderModel,
    bin_representatives,
    enforce_monotone_survival,
    pmf_to_survival,
    survival_to_pmf,
)
from src.models.benchmark_feed import (
    BenchmarkDistributionAdapter,
    GaussianBenchmarkAdapter,
    ImpliedVolBenchmarkAdapter,
    NBMHourlyEntry,
    NBMStationBulletinParser,
)
from src.models.ensemble import (
    DEFAULT_ENSEMBLE_WEIGHTS,
    LogOddsEnsemble,
    brier_score,
    crps_discrete,
    edge_realized_correlation,
    evaluate_calibration,
    multiclass_log_loss,
)

if TYPE_CHECKING:
    from src.models.ladder_xgb import LadderXGBModel
    from src.models.nn_model import LadderMLPModel


def __getattr__(name: str) -> Any:
    """Lazy-load heavy ML backends so hot-path execution imports stay lightweight."""
    if name == "LadderXGBModel":
        from src.models.ladder_xgb import LadderXGBModel

        return LadderXGBModel
    if name == "LadderMLPModel":
        from src.models.nn_model import LadderMLPModel

        return LadderMLPModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_DELTAS",
    "DEFAULT_ENSEMBLE_WEIGHTS",
    "BaseLadderModel",
    "BenchmarkDistributionAdapter",
    "GaussianBenchmarkAdapter",
    "ImpliedVolBenchmarkAdapter",
    "LadderMLPModel",
    "LadderXGBModel",
    "LogOddsEnsemble",
    "NBMHourlyEntry",
    "NBMStationBulletinParser",
    "bin_representatives",
    "brier_score",
    "crps_discrete",
    "edge_realized_correlation",
    "enforce_monotone_survival",
    "evaluate_calibration",
    "multiclass_log_loss",
    "pmf_to_survival",
    "survival_to_pmf",
]

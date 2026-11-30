"""External benchmark forecast distribution adapters (NBM station bulletins & implied volatility)."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from src.models.base import DEFAULT_DELTAS, survival_to_pmf
from src.schemas import ForecastDistribution


class NBMHourlyEntry(BaseModel):
    """Parsed single-hour Gaussian outlook from an NBM (National Blend of Models) station bulletin."""

    model_config = ConfigDict(frozen=True)

    station_id: str = Field(..., min_length=1)
    valid_hour_utc: int = Field(..., ge=0, le=23)
    mean_temp_f: float
    std_temp_f: float = Field(..., gt=0.0)


class BenchmarkDistributionAdapter(ABC):
    """Abstract adapter converting an independent external distribution onto the ladder grid."""

    source_name: str = "benchmark"

    @abstractmethod
    def to_distribution(
        self,
        event_id: str,
        reference_value: float,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        generated_at: datetime | None = None,
    ) -> ForecastDistribution:
        """Convert external benchmark forecast into a normalized ForecastDistribution."""


class GaussianBenchmarkAdapter(BenchmarkDistributionAdapter):
    """Maps a normal distribution N(mu, sigma^2) onto discrete threshold survival probabilities.

    With `continuity_correction = 0.5` (appropriate for integer-rounded weather readings like
    METAR temperatures), the event `round(Y) >= T` corresponds to `Y >= T - 0.5`, so:
        P(Y >= T) = 1 - Phi((T - 0.5 - mu) / sigma)
    """

    source_name = "nbm_benchmark"

    def __init__(
        self,
        mean: float,
        std: float,
        continuity_correction: float = 0.5,
        source_name: str = "nbm_benchmark",
    ) -> None:
        if std <= 0.0:
            raise ValueError(f"Benchmark std must be positive, got {std}")
        self.mean = float(mean)
        self.std = float(std)
        self.continuity_correction = float(continuity_correction)
        self.source_name = source_name

    def survival_array(
        self,
        reference_value: float,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
    ) -> np.ndarray:
        thresholds = reference_value + np.asarray(deltas, dtype=np.float64)
        z = (thresholds - self.continuity_correction - self.mean) / self.std
        return np.clip(norm.sf(z), 0.0, 1.0)

    def to_distribution(
        self,
        event_id: str,
        reference_value: float,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        generated_at: datetime | None = None,
    ) -> ForecastDistribution:
        survival = self.survival_array(reference_value=reference_value, deltas=deltas)
        pmf = survival_to_pmf(survival, enforce_monotone=False)
        return ForecastDistribution(
            event_id=event_id,
            source=self.source_name,
            reference_value=reference_value,
            deltas=[float(k) for k in deltas],
            survival_probs=survival.tolist(),
            pmf_probs=pmf.tolist(),
            generated_at=generated_at or datetime.now(UTC),
            metadata={
                "mean": self.mean,
                "std": self.std,
                "continuity_correction": self.continuity_correction,
            },
        )


class NBMStationBulletinParser:
    """Parser for NOAA/NWS NBM (National Blend of Models) hourly text station bulletins.

    Expected bulletin snippet format (standard NBM NBE/NBH text product rows):
        KLAX   NBM V4.2 NBH GUIDANCE   08/10/2026  1200 UTC
        UTC   13  14  15  16  17  18
        TMP   71  72  74  75  76  76
        TSD  1.4 1.5 1.7 1.8 1.9 2.0
    """

    _STATION_RE = re.compile(r"^\s*([A-Z0-9]{3,5})\s+NBM\b")

    @classmethod
    def parse_text_bulletin(
        cls,
        bulletin_text: str,
        station_id: str | None = None,
        default_std: float = 1.6,
    ) -> list[NBMHourlyEntry]:
        """Extract hourly (mean_temp_f, std_temp_f) entries from an NBM text bulletin."""
        detected_station = station_id
        hours: list[int] = []
        temps: list[float] = []
        stds: list[float] = []

        for raw_line in bulletin_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if detected_station is None:
                m = cls._STATION_RE.match(line)
                if m:
                    detected_station = m.group(1)
            tokens = line.split()
            if not tokens:
                continue
            tag = tokens[0].upper()
            if tag in {"UTC", "HR"}:
                hours = [int(tok) % 24 for tok in tokens[1:]]
            elif tag == "TMP":
                temps = [float(tok) for tok in tokens[1:]]
            elif tag in {"TSD", "TSTD", "SD"}:
                stds = [float(tok) for tok in tokens[1:]]

        if not detected_station:
            raise ValueError("Could not determine station_id from NBM bulletin")
        if not hours or not temps:
            raise ValueError("NBM bulletin must contain both UTC/HR and TMP rows")
        if len(hours) != len(temps):
            raise ValueError(
                f"Mismatched NBM column counts: {len(hours)} hours vs {len(temps)} TMP values"
            )
        if stds and len(stds) != len(hours):
            raise ValueError(
                f"Mismatched NBM column counts: {len(hours)} hours vs {len(stds)} TSD values"
            )

        resolved_stds = stds if stds else [default_std] * len(hours)
        return [
            NBMHourlyEntry(
                station_id=detected_station,
                valid_hour_utc=hr,
                mean_temp_f=mu,
                std_temp_f=max(sd, 0.1),
            )
            for hr, mu, sd in zip(hours, temps, resolved_stds, strict=True)
        ]

    @classmethod
    def entry_to_adapter(
        cls,
        entry: NBMHourlyEntry,
        continuity_correction: float = 0.5,
    ) -> GaussianBenchmarkAdapter:
        """Wrap a parsed NBMHourlyEntry as a BenchmarkDistributionAdapter."""
        return GaussianBenchmarkAdapter(
            mean=entry.mean_temp_f,
            std=entry.std_temp_f,
            continuity_correction=continuity_correction,
            source_name="nbm_benchmark",
        )

    @staticmethod
    def batch_survival_from_normal(
        means: np.ndarray,
        stds: np.ndarray,
        reference_values: np.ndarray,
        deltas: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_DELTAS,
        continuity_correction: float = 0.5,
    ) -> np.ndarray:
        """Vectorized conversion of N Gaussian forecasts into an (N, M) survival matrix."""
        mu = np.asarray(means, dtype=np.float64)[:, np.newaxis]
        sigma = np.maximum(np.asarray(stds, dtype=np.float64)[:, np.newaxis], 1e-6)
        refs = np.asarray(reference_values, dtype=np.float64)[:, np.newaxis]
        d = np.asarray(deltas, dtype=np.float64)[np.newaxis, :]
        thresholds = refs + d
        z = (thresholds - continuity_correction - mu) / sigma
        return np.clip(norm.sf(z), 0.0, 1.0)


class ImpliedVolBenchmarkAdapter(BenchmarkDistributionAdapter):
    """Adapter for financial/crypto threshold ladders backed by Black-Scholes log-normal IV.

    Computes risk-neutral (or drift-adjusted) exceedance probabilities:
        P(S_T >= K) = Phi( (ln(S_0 / K) + (drift - 0.5 * iv^2) * tau) / (iv * sqrt(tau)) )
    """

    source_name = "implied_vol_benchmark"

    def __init__(
        self,
        spot_price: float,
        annualized_iv: float,
        time_to_expiry_years: float,
        annual_drift: float = 0.0,
    ) -> None:
        if spot_price <= 0.0:
            raise ValueError("spot_price must be positive")
        if annualized_iv <= 0.0:
            raise ValueError("annualized_iv must be positive")
        if time_to_expiry_years <= 0.0:
            raise ValueError("time_to_expiry_years must be positive")
        self.spot_price = float(spot_price)
        self.annualized_iv = float(annualized_iv)
        self.time_to_expiry_years = float(time_to_expiry_years)
        self.annual_drift = float(annual_drift)

    def to_distribution(
        self,
        event_id: str,
        reference_value: float | None = None,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
        generated_at: datetime | None = None,
    ) -> ForecastDistribution:
        ref = self.spot_price if reference_value is None else float(reference_value)
        thresholds = ref + np.asarray(deltas, dtype=np.float64)
        vol_sqrt_t = self.annualized_iv * math.sqrt(self.time_to_expiry_years)
        drift_term = (self.annual_drift - 0.5 * self.annualized_iv**2) * self.time_to_expiry_years

        survival = np.empty(len(thresholds), dtype=np.float64)
        for i, strike in enumerate(thresholds):
            if strike <= 0.0:
                survival[i] = 1.0
            else:
                d2 = (math.log(self.spot_price / strike) + drift_term) / vol_sqrt_t
                survival[i] = float(norm.cdf(d2))

        survival = np.clip(survival, 0.0, 1.0)
        pmf = survival_to_pmf(survival, enforce_monotone=True)
        return ForecastDistribution(
            event_id=event_id,
            source=self.source_name,
            reference_value=ref,
            deltas=[float(k) for k in deltas],
            survival_probs=survival.tolist(),
            pmf_probs=pmf.tolist(),
            generated_at=generated_at or datetime.now(UTC),
            metadata={
                "spot_price": self.spot_price,
                "annualized_iv": self.annualized_iv,
                "time_to_expiry_years": self.time_to_expiry_years,
                "annual_drift": self.annual_drift,
            },
        )

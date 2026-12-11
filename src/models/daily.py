"""Daily high/low temperature forecasting pipeline with NWS CLI peak bias & intraday truncation.

Unlike hourly Kalshi temperature markets (which settle on top-of-hour METAR readings and center
on current spot temperature), Kalshi daily high/low markets:
1. Settle on the NWS Daily Climate Report (CLI), which captures the true 1-min/5-min intraday
   extreme rather than the max/min of hourly :53 METARs (introducing a systematic CLI peak bias).
2. Trade primarily as 2°F range brackets `P(a <= Y <= b)` plus upper/lower tail thresholds.
3. Are path-dependent during the day: once `T_max_so_far` is observed, the final daily high
   cannot settle strictly below `T_max_so_far` (and symmetrically for daily lows).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.data.features import KNOWN_STATION_COORDS, solar_geometry
from src.models.base import (
    bin_representatives,
    enforce_monotone_survival,
    pmf_to_survival,
    survival_to_pmf,
)
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser
from src.models.ensemble import LogOddsEnsemble
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.schemas import ForecastDistribution

DEFAULT_DAILY_DELTAS: tuple[float, ...] = (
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
)


class DailyTargetType(StrEnum):
    """Target extreme for a Kalshi daily temperature market."""

    DAILY_HIGH = "daily_high"
    DAILY_LOW = "daily_low"


class DailyFeatureSnapshot(BaseModel):
    """Point-in-time feature snapshot for a daily high or low market."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., min_length=1)
    station_id: str = Field(..., min_length=1)
    trade_date: date
    as_of: datetime = Field(default_factory=lambda: datetime.now(UTC))
    target_type: DailyTargetType = Field(default=DailyTargetType.DAILY_HIGH)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)

    baseline_daily_forecast: float = Field(
        ...,
        description="Baseline NBM/HRRR forecasted daily high or low (°F); ladder center reference.",
    )
    hrrr_daily_forecast: float | None = Field(default=None)
    nbm_daily_forecast: float | None = Field(default=None)
    nbm_daily_std: float = Field(default=2.2, gt=0.0)
    ecmwf_daily_forecast: float | None = Field(default=None)
    gfs_daily_forecast: float | None = Field(default=None)

    current_temp: float = Field(..., description="Latest live METAR temperature (°F).")
    observed_extreme_so_far: float | None = Field(
        default=None,
        description="Running observed daily max (for DAILY_HIGH) or min (for DAILY_LOW) so far.",
    )
    hours_remaining_in_day: float = Field(
        default=12.0,
        ge=0.0,
        le=24.0,
        description="Hours remaining until the NWS CLI local-standard-time settlement day ends.",
    )
    cli_peak_bias_f: float = Field(
        default=0.7,
        ge=0.0,
        le=4.0,
        description=(
            "Magnitude (°F) of NWS CLI 5-min peak bias vs. hourly METAR extremes "
            "(added for DAILY_HIGH, subtracted for DAILY_LOW)."
        ),
    )
    covariates: dict[str, float] = Field(
        default_factory=dict,
        description="Optional live/forecast covariates (cloud_cover, dewpoint, wind_u, wind_v).",
    )


class NWSCLIBiasAdjuster:
    """Estimates and applies systematic NWS CLI 5-minute peak bias vs. hourly METAR extremes."""

    def __init__(self, default_high_bias_f: float = 0.7, default_low_bias_f: float = -0.6) -> None:
        self.high_bias_f = float(default_high_bias_f)
        self.low_bias_f = float(default_low_bias_f)

    def fit(
        self,
        cli_settled_temps: np.ndarray,
        hourly_metar_extremes: np.ndarray,
        target_type: DailyTargetType = DailyTargetType.DAILY_HIGH,
    ) -> float:
        """Fit empirical mean signed bias `mean(CLI - hourly_METAR_extreme)` for a station."""
        cli = np.asarray(cli_settled_temps, dtype=np.float64)
        metar = np.asarray(hourly_metar_extremes, dtype=np.float64)
        if len(cli) == 0 or len(cli) != len(metar):
            raise ValueError("cli_settled_temps and hourly_metar_extremes must be non-empty")
        bias = float(np.mean(cli - metar))
        if target_type == DailyTargetType.DAILY_HIGH:
            self.high_bias_f = bias
        else:
            self.low_bias_f = bias
        return bias

    def signed_bias(self, target_type: DailyTargetType) -> float:
        """Return signed °F offset to convert hourly-METAR-equivalent extreme to NWS CLI."""
        return self.high_bias_f if target_type == DailyTargetType.DAILY_HIGH else self.low_bias_f


class DailyFeatureBuilder:
    """Builds fixed-order feature vectors for daily high/low forecasting models."""

    def __init__(
        self,
        covariate_keys: tuple[str, ...] = (
            "cloud_cover",
            "dewpoint",
            "wind_u",
            "wind_v",
            "pressure_hpa",
        ),
    ) -> None:
        self.covariate_keys = covariate_keys
        self._feature_names = [
            "baseline_daily_forecast",
            "nbm_daily_std",
            "hrrr_vs_baseline",
            "nbm_vs_baseline",
            "multi_model_std",
            "current_temp",
            "gap_forecast_minus_current",
            "observed_extreme_so_far",
            "gap_forecast_minus_extreme",
            "has_observed_extreme",
            "hours_remaining_in_day",
            "signed_cli_bias_f",
            "is_daily_high",
            "solar_elevation_deg",
            "local_solar_hour_sin",
            "local_solar_hour_cos",
            "doy_sin",
            "doy_cos",
            *covariate_keys,
        ]

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @staticmethod
    def _resolve_coords(snapshot: DailyFeatureSnapshot) -> tuple[float, float] | None:
        if snapshot.latitude is not None and snapshot.longitude is not None:
            return snapshot.latitude, snapshot.longitude
        return KNOWN_STATION_COORDS.get(snapshot.station_id.strip().upper())

    def transform_one(self, snapshot: DailyFeatureSnapshot) -> np.ndarray:
        """Convert a DailyFeatureSnapshot into a 1D float64 feature vector."""
        base = snapshot.baseline_daily_forecast
        hrrr = snapshot.hrrr_daily_forecast if snapshot.hrrr_daily_forecast is not None else base
        nbm = snapshot.nbm_daily_forecast if snapshot.nbm_daily_forecast is not None else base

        model_vals = [
            v
            for v in (
                snapshot.hrrr_daily_forecast,
                snapshot.nbm_daily_forecast,
                snapshot.ecmwf_daily_forecast,
                snapshot.gfs_daily_forecast,
            )
            if v is not None
        ]
        multi_model_std = float(np.std(model_vals)) if len(model_vals) >= 2 else 0.0

        has_obs = 1.0 if snapshot.observed_extreme_so_far is not None else 0.0
        obs_ext = (
            snapshot.observed_extreme_so_far
            if snapshot.observed_extreme_so_far is not None
            else snapshot.current_temp
        )
        is_high = 1.0 if snapshot.target_type == DailyTargetType.DAILY_HIGH else 0.0
        signed_cli_bias = (
            snapshot.cli_peak_bias_f if is_high > 0.5 else -abs(snapshot.cli_peak_bias_f)
        )

        doy = snapshot.trade_date.timetuple().tm_yday
        doy_angle = 2.0 * math.pi * doy / 365.25
        coords = self._resolve_coords(snapshot)
        if coords is not None:
            solar_elev, local_solar_hour = solar_geometry(snapshot.as_of, coords[0], coords[1])
            local_angle = 2.0 * math.pi * local_solar_hour / 24.0
        else:
            solar_elev = 0.0
            local_angle = 2.0 * math.pi * (snapshot.as_of.hour / 24.0)

        vec: list[float] = [
            base,
            snapshot.nbm_daily_std,
            hrrr - base,
            nbm - base,
            multi_model_std,
            snapshot.current_temp,
            base - snapshot.current_temp,
            obs_ext,
            base - obs_ext,
            has_obs,
            snapshot.hours_remaining_in_day,
            signed_cli_bias,
            is_high,
            solar_elev,
            math.sin(local_angle),
            math.cos(local_angle),
            math.sin(doy_angle),
            math.cos(doy_angle),
        ]
        for key in self.covariate_keys:
            vec.append(float(snapshot.covariates.get(key, 0.0)))
        return np.asarray(vec, dtype=np.float64)

    def transform_batch(self, snapshots: list[DailyFeatureSnapshot]) -> np.ndarray:
        if not snapshots:
            return np.empty((0, len(self._feature_names)), dtype=np.float64)
        return np.vstack([self.transform_one(s) for s in snapshots])


def apply_intraday_extreme_truncation(
    distribution: ForecastDistribution,
    observed_extreme: float,
    target_type: DailyTargetType = DailyTargetType.DAILY_HIGH,
) -> ForecastDistribution:
    """Enforce physical truncation given running intraday observed extreme (`T_max`/`T_min`).

    - For `DAILY_HIGH`: zeroes PMF bins strictly below `observed_extreme` and renormalizes.
    - For `DAILY_LOW`: zeroes PMF bins strictly above `observed_extreme` and renormalizes.
    """
    pmf = np.asarray(distribution.pmf_probs, dtype=np.float64).copy()
    deltas_arr = np.asarray(distribution.deltas, dtype=np.float64)
    bin_vals = distribution.reference_value + bin_representatives(deltas_arr)

    if target_type == DailyTargetType.DAILY_HIGH:
        valid_mask = bin_vals >= observed_extreme - 1e-9
        fallback_idx = len(pmf) - 1
    else:
        valid_mask = bin_vals <= observed_extreme + 1e-9
        fallback_idx = 0

    pmf = np.where(valid_mask, pmf, 0.0)
    total = float(np.sum(pmf))
    if total > 1e-12:
        pmf = pmf / total
    else:
        # Extreme realized value lies outside ladder grid -> concentrate mass at boundary bin
        pmf = np.zeros_like(pmf)
        pmf[fallback_idx] = 1.0

    surv = enforce_monotone_survival(pmf_to_survival(pmf))
    norm_pmf = survival_to_pmf(surv, enforce_monotone=False)

    meta = dict(distribution.metadata)
    meta["truncated_to_observed_extreme"] = float(observed_extreme)
    meta["target_type"] = target_type.value

    return ForecastDistribution(
        event_id=distribution.event_id,
        source=distribution.source,
        reference_value=distribution.reference_value,
        deltas=list(distribution.deltas),
        survival_probs=surv.tolist(),
        pmf_probs=norm_pmf.tolist(),
        generated_at=distribution.generated_at,
        metadata=meta,
    )


class DailyWeatherForecastPipeline:
    """Forecasts daily high/low temperature distributions centered on baseline NBM/HRRR forecast.

    Combines `LadderXGBModel` + `LadderMLPModel` + CLI-bias-adjusted NBM `GaussianBenchmarkAdapter`
    via `LogOddsEnsemble`, then applies hard intraday truncation against `observed_extreme_so_far`.
    """

    def __init__(
        self,
        deltas: tuple[float, ...] | list[float] = DEFAULT_DAILY_DELTAS,
        xgb_params: dict[str, Any] | None = None,
        mlp_epochs: int = 50,
        mlp_patience: int = 10,
        cli_bias_adjuster: NWSCLIBiasAdjuster | None = None,
        random_state: int = 42,
    ) -> None:
        self.deltas = tuple(float(k) for k in deltas)
        self.builder = DailyFeatureBuilder()
        self.cli_bias_adjuster = cli_bias_adjuster or NWSCLIBiasAdjuster()
        self.ladder_model = LadderXGBModel(
            deltas=self.deltas, xgb_params=xgb_params, random_state=random_state
        )
        self.nn_model = LadderMLPModel(
            deltas=self.deltas,
            epochs=mlp_epochs,
            patience=mlp_patience,
            random_state=random_state,
        )
        self.ensemble = LogOddsEnsemble()
        self._is_fitted = False

    def fit(
        self,
        snapshots: list[DailyFeatureSnapshot],
        realized_cli_temps: np.ndarray,
        fit_ensemble_weights: bool = True,
    ) -> DailyWeatherForecastPipeline:
        """Fit daily models against realized NWS CLI targets relative to baseline daily forecast."""
        X = self.builder.transform_batch(snapshots)
        cli = np.asarray(realized_cli_temps, dtype=np.float64)
        refs = np.array([s.baseline_daily_forecast for s in snapshots], dtype=np.float64)
        y_deltas = cli - refs

        if fit_ensemble_weights and len(snapshots) >= 60:
            split = int(0.70 * len(snapshots))
            self.ladder_model.fit(
                X[:split], y_deltas[:split], calibrate_temperature=True, calibration_splits=3
            )
            self.nn_model.fit(X[:split], y_deltas[:split])

            surv_xgb = self.ladder_model.predict_survival(X[split:])
            surv_nn = self.nn_model.predict_survival(X[split:])
            nbm_means = np.array(
                [
                    (s.nbm_daily_forecast or s.baseline_daily_forecast)
                    + self.cli_bias_adjuster.signed_bias(s.target_type)
                    for s in snapshots[split:]
                ],
                dtype=np.float64,
            )
            nbm_stds = np.array([s.nbm_daily_std for s in snapshots[split:]], dtype=np.float64)
            surv_nbm = NBMStationBulletinParser.batch_survival_from_normal(
                means=nbm_means,
                stds=nbm_stds,
                reference_values=refs[split:],
                deltas=self.deltas,
            )
            self.ensemble = LogOddsEnsemble.fit_weights(
                {"ladder": surv_xgb, "nn": surv_nn, "benchmark": surv_nbm},
                deltas=self.deltas,
                realized_deltas=y_deltas[split:],
                objective="crps",
            )

        # Refit production base models on full dataset
        self.ladder_model.fit(X, y_deltas)
        self.nn_model.fit(X, y_deltas)
        self._is_fitted = True
        return self

    def predict_distribution(
        self,
        snapshot: DailyFeatureSnapshot,
        apply_truncation: bool = True,
    ) -> ForecastDistribution:
        """Produce a CLI-adjusted, optionally truncated daily ForecastDistribution."""
        if not self._is_fitted:
            raise RuntimeError("DailyWeatherForecastPipeline must be fitted before predict")

        feat_vec = self.builder.transform_one(snapshot)
        ref = float(snapshot.baseline_daily_forecast)
        now = snapshot.as_of

        dist_ladder = self.ladder_model.predict_distribution(
            feat_vec, event_id=snapshot.event_id, reference_value=ref, generated_at=now
        )
        dist_nn = self.nn_model.predict_distribution(
            feat_vec, event_id=snapshot.event_id, reference_value=ref, generated_at=now
        )

        # Anchor NBM benchmark with systematic NWS CLI 5-minute peak bias
        cli_offset = (
            snapshot.cli_peak_bias_f
            if snapshot.target_type == DailyTargetType.DAILY_HIGH
            else -abs(snapshot.cli_peak_bias_f)
        )
        nbm_base = (
            snapshot.nbm_daily_forecast
            if snapshot.nbm_daily_forecast is not None
            else snapshot.baseline_daily_forecast
        )
        dist_nbm = GaussianBenchmarkAdapter(
            mean=nbm_base + cli_offset,
            std=snapshot.nbm_daily_std,
            continuity_correction=0.5,
            source_name="nbm_daily_cli_adjusted",
        ).to_distribution(
            event_id=snapshot.event_id,
            reference_value=ref,
            deltas=self.deltas,
            generated_at=now,
        )

        blended = self.ensemble.blend_distributions(
            {"ladder": dist_ladder, "nn": dist_nn, "benchmark": dist_nbm},
            source="daily_log_odds_ensemble",
            generated_at=now,
        )

        if apply_truncation and snapshot.observed_extreme_so_far is not None:
            return apply_intraday_extreme_truncation(
                blended,
                observed_extreme=snapshot.observed_extreme_so_far,
                target_type=snapshot.target_type,
            )
        return blended

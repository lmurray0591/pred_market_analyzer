"""Feature engineering pipeline including live-vs-baseline disagreement features.

In threshold-ladder prediction markets (e.g., hourly temperature markets), a key source
of alpha is measuring how live physical/spot observations diverge from the baseline
external forecast model (e.g., HRRR thinks it is cloudy and 70°F, while the live METAR
station reads clear skies and 71.5°F).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class BaselineForecast(BaseModel):
    """External model forecast for the current and target settlement periods."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(default="hrrr", min_length=1)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    current_value_forecast: float = Field(
        ...,
        description="Baseline model's prediction for the current observation timestamp.",
    )
    target_value_forecast: float = Field(
        ...,
        description="Baseline model's point forecast for the market settlement timestamp.",
    )
    forecast_std: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional forecast uncertainty sigma from the baseline model.",
    )
    covariates: dict[str, float] = Field(
        default_factory=dict,
        description="Aux baseline model variables (e.g., cloud_cover, dewpoint, wind_kt, solar_w_m2).",
    )


class LiveSensorReading(BaseModel):
    """Live spot / physical sensor observation plus short historical lag window."""

    model_config = ConfigDict(frozen=True)

    station_id: str = Field(..., min_length=1)
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    actual_value: float = Field(
        ...,
        description="Latest realized spot/sensor reading (e.g., METAR temperature in °F).",
    )
    recent_values: list[float] = Field(
        default_factory=list,
        description="Recent historical readings ordered oldest -> newest (excluding actual_value).",
    )
    covariates: dict[str, float] = Field(
        default_factory=dict,
        description="Live observed covariates matching BaselineForecast.covariates keys.",
    )


class FeatureSnapshot(BaseModel):
    """Combined observation ready to be transformed into a fixed-order feature vector."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., min_length=1)
    station_id: str = Field(..., min_length=1)
    target_time: datetime
    baseline: BaselineForecast
    live: LiveSensorReading


class DisagreementFeatureBuilder:
    """Transforms FeatureSnapshots into numeric feature arrays with explicit disagreement terms.

    Core disagreement signals:
    - `disagreement_value = live_actual - baseline_current_forecast`
    - `expected_delta_from_live = baseline_target_forecast - live_actual`
    - `baseline_delta = baseline_target_forecast - baseline_current_forecast`
    - Per-covariate disagreement: `live_cov[k] - baseline_cov[k]`
    """

    def __init__(
        self,
        covariate_keys: tuple[str, ...] = ("cloud_cover", "dewpoint", "wind_speed", "solar_flux"),
        n_lags: int = 3,
    ) -> None:
        if n_lags < 1:
            raise ValueError("n_lags must be >= 1")
        self.covariate_keys = covariate_keys
        self.n_lags = n_lags
        self._feature_names = self._build_feature_names()

    def _build_feature_names(self) -> list[str]:
        names = [
            "live_actual",
            "baseline_current_forecast",
            "baseline_target_forecast",
            "baseline_forecast_std",
            "disagreement_value",
            "expected_delta_from_live",
            "baseline_implied_delta",
            "lag_1_change",
            "lag_window_change",
            "lag_rolling_mean_diff",
            "lag_rolling_std",
            "hour_sin",
            "hour_cos",
            "doy_sin",
            "doy_cos",
            "is_daytime",
            "obs_age_minutes",
            "minutes_to_settlement",
        ]
        for key in self.covariate_keys:
            names.extend(
                [
                    f"live_{key}",
                    f"baseline_{key}",
                    f"disagreement_{key}",
                ]
            )
        return names

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def transform_one(self, snapshot: FeatureSnapshot) -> np.ndarray:
        """Convert a single FeatureSnapshot into a 1D float64 feature vector."""
        live = snapshot.live
        base = snapshot.baseline

        disagreement_value = live.actual_value - base.current_value_forecast
        expected_delta_from_live = base.target_value_forecast - live.actual_value
        baseline_implied_delta = base.target_value_forecast - base.current_value_forecast
        forecast_std = base.forecast_std if base.forecast_std is not None else 1.0

        recent = live.recent_values[-self.n_lags :]
        if recent:
            lag_1_change = live.actual_value - recent[-1]
            lag_window_change = live.actual_value - recent[0]
            series = np.array([*recent, live.actual_value], dtype=np.float64)
            lag_rolling_mean_diff = live.actual_value - float(np.mean(series))
            lag_rolling_std = float(np.std(series))
        else:
            lag_1_change = 0.0
            lag_window_change = 0.0
            lag_rolling_mean_diff = 0.0
            lag_rolling_std = 0.0

        t = snapshot.target_time
        hour_frac = t.hour + t.minute / 60.0
        hour_angle = 2.0 * math.pi * hour_frac / 24.0
        doy = t.timetuple().tm_yday
        doy_angle = 2.0 * math.pi * doy / 365.25
        if "solar_flux" in base.covariates or "solar_flux" in live.covariates:
            max_solar = max(
                float(base.covariates.get("solar_flux", 0.0)),
                float(live.covariates.get("solar_flux", 0.0)),
            )
            is_daytime = 1.0 if max_solar > 0.005 else 0.0
        else:
            is_daytime = 1.0 if 7.0 <= hour_frac <= 19.0 else 0.0

        obs_age_min = max(
            0.0, min(120.0, (base.issued_at - live.observed_at).total_seconds() / 60.0)
        )
        mins_to_settle = max(
            0.0, min(120.0, (snapshot.target_time - base.issued_at).total_seconds() / 60.0)
        )

        features: list[float] = [
            live.actual_value,
            base.current_value_forecast,
            base.target_value_forecast,
            forecast_std,
            disagreement_value,
            expected_delta_from_live,
            baseline_implied_delta,
            lag_1_change,
            lag_window_change,
            lag_rolling_mean_diff,
            lag_rolling_std,
            math.sin(hour_angle),
            math.cos(hour_angle),
            math.sin(doy_angle),
            math.cos(doy_angle),
            is_daytime,
            obs_age_min,
            mins_to_settle,
        ]

        for key in self.covariate_keys:
            live_val = live.covariates.get(key, 0.0)
            base_val = base.covariates.get(key, 0.0)
            features.extend([live_val, base_val, live_val - base_val])

        return np.asarray(features, dtype=np.float64)

    def transform_batch(self, snapshots: list[FeatureSnapshot]) -> np.ndarray:
        """Convert a list of FeatureSnapshots into a 2D (N, D) float64 matrix."""
        if not snapshots:
            return np.empty((0, len(self._feature_names)), dtype=np.float64)
        return np.vstack([self.transform_one(s) for s in snapshots])

    def to_feature_dict(self, snapshot: FeatureSnapshot) -> dict[str, float]:
        """Return named feature dictionary for debugging, logging, or inspection."""
        vec = self.transform_one(snapshot)
        return dict(zip(self._feature_names, vec.tolist(), strict=True))

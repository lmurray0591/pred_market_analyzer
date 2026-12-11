"""Feature engineering pipeline including live-vs-baseline disagreement features.

In threshold-ladder prediction markets (e.g., hourly temperature markets), a key source
of alpha is measuring how live physical/spot observations diverge from the baseline
external forecast model (e.g., HRRR thinks it is cloudy and 70°F, while the live METAR
station reads clear skies and 71.5°F).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

# Built-in fallback coordinates for common Kalshi ICAO stations so callers constructing
# FeatureSnapshot without explicit lat/lon still get accurate local solar geometry.
KNOWN_STATION_COORDS: dict[str, tuple[float, float]] = {
    "KLAX": (33.9425, -118.4081),
    "KNYC": (40.7789, -73.9692),
    "KORD": (41.9742, -87.9073),
    "KMIA": (25.7959, -80.2870),
    "KAUS": (30.1975, -97.6664),
    "KDCA": (38.8512, -77.0402),
    "KBOS": (42.3656, -71.0096),
}

DEFAULT_COVARIATE_KEYS: tuple[str, ...] = (
    "cloud_cover",
    "dewpoint",
    "wind_speed",
    "wind_u",
    "wind_v",
    "solar_flux",
    "pressure_hpa",
)


def wind_speed_dir_to_uv(speed: float, direction_deg: float | None) -> tuple[float, float]:
    """Convert meteorological wind speed and direction (degrees FROM north) to (u, v) components."""
    if direction_deg is None or speed <= 0.0:
        return 0.0, 0.0
    rad = math.radians(direction_deg)
    u = -float(speed) * math.sin(rad)
    v = -float(speed) * math.cos(rad)
    return round(u, 4), round(v, 4)


def solar_geometry(dt: datetime, latitude: float, longitude: float) -> tuple[float, float]:
    """Return (solar_elevation_deg, local_solar_hour) for a UTC timestamp and station coords.

    Uses the NOAA / Spencer solar declination and equation-of-time approximation, which is
    accurate to within ~0.5° across all latitudes and seasons.
    """
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    doy = utc_dt.timetuple().tm_yday
    utc_hour = utc_dt.hour + utc_dt.minute / 60.0 + utc_dt.second / 3600.0

    # Fractional year gamma (radians)
    gamma = 2.0 * math.pi / 365.25 * (doy - 1 + (utc_hour - 12.0) / 24.0)

    # Equation of time (minutes)
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    # Solar declination (radians)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )

    local_solar_hour = (utc_hour + longitude / 15.0 + eot_min / 60.0) % 24.0
    hour_angle_rad = math.radians(15.0 * (local_solar_hour - 12.0))
    lat_rad = math.radians(latitude)

    sin_elev = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle_rad)
    )
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_elev))))
    return elev_deg, local_solar_hour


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
        description=(
            "Aux baseline model variables at the current observation timestamp "
            "(e.g., cloud_cover, dewpoint, wind_speed, wind_u, wind_v, solar_flux, pressure_hpa)."
        ),
    )
    target_covariates: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Aux baseline model variables at the target settlement timestamp "
            "(matching covariates keys)."
        ),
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
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)


class DisagreementFeatureBuilder:
    """Transforms FeatureSnapshots into numeric feature arrays with explicit disagreement terms.

    Core disagreement signals:
    - `disagreement_value = live_actual - baseline_current_forecast`
    - `expected_delta_from_live = baseline_target_forecast - live_actual`
    - `baseline_delta = baseline_target_forecast - baseline_current_forecast`
    - Per-covariate disagreement: `live_cov[k] - baseline_cov[k]`
    - Per-covariate target-hour forecast & forecast change:
      `baseline_target_cov[k]` and `baseline_target_cov[k] - baseline_cov[k]`
    - Local solar geometry (`solar_elevation_deg`, `solar_elevation_change`, `is_daytime`)
    - Derived thermodynamic & synoptic features (dewpoint depression, 3h pressure tendency)
    """

    def __init__(
        self,
        covariate_keys: tuple[str, ...] = DEFAULT_COVARIATE_KEYS,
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
            "solar_elevation_deg",
            "solar_elevation_change",
            "local_solar_hour_sin",
            "local_solar_hour_cos",
            "is_daytime",
            "live_dewpoint_depression",
            "baseline_dewpoint_depression",
            "disagreement_dewpoint_depression",
            "baseline_target_dewpoint_depression",
            "pressure_tendency_3h",
        ]
        for key in self.covariate_keys:
            names.extend(
                [
                    f"live_{key}",
                    f"baseline_{key}",
                    f"disagreement_{key}",
                    f"baseline_target_{key}",
                    f"baseline_delta_{key}",
                ]
            )
        return names

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @staticmethod
    def _resolve_coords(snapshot: FeatureSnapshot) -> tuple[float, float] | None:
        if snapshot.latitude is not None and snapshot.longitude is not None:
            return snapshot.latitude, snapshot.longitude
        return KNOWN_STATION_COORDS.get(snapshot.station_id.strip().upper())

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

        coords = self._resolve_coords(snapshot)
        if coords is not None:
            lat, lon = coords
            solar_elev, local_solar_hour = solar_geometry(t, lat, lon)
            prev_elev, _ = solar_geometry(t - timedelta(hours=1), lat, lon)
            solar_elev_change = solar_elev - prev_elev
            local_hour_angle = 2.0 * math.pi * local_solar_hour / 24.0
            is_daytime = 1.0 if solar_elev > 0.0 else 0.0
        else:
            # Safe fallback when station coordinates are unavailable
            local_hour_angle = hour_angle
            is_daytime = 1.0 if 7.0 <= hour_frac <= 19.0 else 0.0
            solar_elev = 30.0 if is_daytime > 0.5 else -30.0
            solar_elev_change = 0.0

        live_dewp = live.covariates.get("dewpoint")
        base_dewp = base.covariates.get("dewpoint")
        target_dewp = base.target_covariates.get("dewpoint", base_dewp)
        live_dp_dep = (live.actual_value - live_dewp) if live_dewp is not None else 0.0
        base_dp_dep = (
            (base.current_value_forecast - base_dewp) if base_dewp is not None else 0.0
        )
        target_dp_dep = (
            (base.target_value_forecast - target_dewp) if target_dewp is not None else 0.0
        )
        disagreement_dp_dep = live_dp_dep - base_dp_dep
        pressure_tendency_3h = float(live.covariates.get("pressure_tendency_3h", 0.0))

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
            solar_elev,
            solar_elev_change,
            math.sin(local_hour_angle),
            math.cos(local_hour_angle),
            is_daytime,
            live_dp_dep,
            base_dp_dep,
            disagreement_dp_dep,
            target_dp_dep,
            pressure_tendency_3h,
        ]

        for key in self.covariate_keys:
            live_val = float(live.covariates.get(key, 0.0))
            base_val = float(base.covariates.get(key, 0.0))
            target_val = float(base.target_covariates.get(key, base_val))
            features.extend(
                [
                    live_val,
                    base_val,
                    live_val - base_val,
                    target_val,
                    target_val - base_val,
                ]
            )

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

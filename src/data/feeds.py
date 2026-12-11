"""External data feed abstractions, METAR weather parser, and synthetic non-Gaussian data generator."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from src.data.features import (
    KNOWN_STATION_COORDS,
    BaselineForecast,
    FeatureSnapshot,
    LiveSensorReading,
    solar_geometry,
    wind_speed_dir_to_uv,
)

# Standard METAR remark high-precision temperature group: T{0|1}TTT{0|1}DDD (tenths of °C)
_METAR_T_GROUP_RE = re.compile(r"\bT([01])(\d{3})([01])(\d{3})\b")
# Standard METAR body integer temp/dewpoint group: e.g., 21/16 or M02/M05
_METAR_BODY_TEMP_RE = re.compile(r"\b(M?\d{2})/(M?\d{2})\b")
# Wind group: direction (3 digits or VRB) + speed (2-3 digits) + optional gust, e.g. 24012G18KT
_METAR_WIND_RE = re.compile(r"\b(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?KT\b")
# Altimeter setting in hundredths of inHg: e.g. A2992 -> 29.92 inHg
_METAR_ALTIM_RE = re.compile(r"\bA(\d{4})\b")
# Sea-level pressure remark in tenths of hPa: e.g. SLP132 -> 1013.2 hPa, SLP985 -> 998.5 hPa
_METAR_SLP_RE = re.compile(r"\bSLP(\d{3})\b")
# 3-hour pressure tendency remark: 5appp (a in 0..3 rising, 4 steady, 5..8 falling; ppp tenths hPa)
_METAR_PRES_TEND_RE = re.compile(r"\bRMK\b.*\b5([0-8])(\d{3})\b")

INHG_TO_HPA = 33.8638866667


def celsius_to_fahrenheit(temp_c: float) -> float:
    return temp_c * 9.0 / 5.0 + 32.0


def inhg_to_hpa(altim_inhg: float) -> float:
    return altim_inhg * INHG_TO_HPA


class DataFeed(ABC):
    """Abstract async data feed interface for live sensor and baseline forecast ingestion."""

    @abstractmethod
    async def fetch_snapshot(
        self, station_id: str, event_id: str, target_time: datetime
    ) -> FeatureSnapshot:
        """Fetch latest aligned live reading and baseline forecast for a target event."""


class METARParser:
    """Parser for aviation METAR observation strings used in Kalshi weather settlement."""

    _SKY_COVER_MAP: dict[str, float] = {
        "SKC": 0.0,
        "CLR": 0.0,
        "FEW": 0.25,
        "SCT": 0.50,
        "BKN": 0.75,
        "OVC": 1.0,
    }

    @classmethod
    def parse_pressure_hpa(cls, raw_metar: str) -> float | None:
        """Extract sea-level or altimeter pressure in hPa from a raw METAR string."""
        slp_match = _METAR_SLP_RE.search(raw_metar)
        if slp_match:
            val = int(slp_match.group(1))
            # Standard WMO decoding: >= 500 -> 9xx.x hPa, < 500 -> 10xx.x hPa
            return round((900.0 + val / 10.0) if val >= 500 else (1000.0 + val / 10.0), 2)
        alt_match = _METAR_ALTIM_RE.search(raw_metar)
        if alt_match:
            inhg = int(alt_match.group(1)) / 100.0
            return round(inhg_to_hpa(inhg), 2)
        return None

    @classmethod
    def parse_pressure_tendency_3h(cls, raw_metar: str) -> float | None:
        """Extract 3-hour barometric tendency (hPa) from METAR RMK 5appp group."""
        match = _METAR_PRES_TEND_RE.search(raw_metar)
        if not match:
            return None
        code = int(match.group(1))
        magnitude = int(match.group(2)) / 10.0
        if code <= 3:
            return round(magnitude, 2)
        if code == 4:
            return 0.0
        return round(-magnitude, 2)

    @classmethod
    def parse_reading(
        cls,
        raw_metar: str,
        station_id: str,
        observed_at: datetime | None = None,
        recent_values: list[float] | None = None,
        pressure_tendency_3h: float | None = None,
    ) -> LiveSensorReading:
        """Parse temperature (°F), dewpoint (°F), wind vector, pressure, and clouds from METAR."""
        temp_c: float | None = None
        dew_c: float | None = None

        t_match = _METAR_T_GROUP_RE.search(raw_metar)
        if t_match:
            t_sign = -1.0 if t_match.group(1) == "1" else 1.0
            d_sign = -1.0 if t_match.group(3) == "1" else 1.0
            temp_c = t_sign * int(t_match.group(2)) / 10.0
            dew_c = d_sign * int(t_match.group(4)) / 10.0
        else:
            b_match = _METAR_BODY_TEMP_RE.search(raw_metar)
            if not b_match:
                raise ValueError(f"Could not parse temperature from METAR: {raw_metar!r}")
            temp_c = cls._parse_signed_int(b_match.group(1))
            dew_c = cls._parse_signed_int(b_match.group(2))

        wind_kt = 0.0
        wind_dir: float | None = None
        w_match = _METAR_WIND_RE.search(raw_metar)
        if w_match:
            dir_tok = w_match.group(1)
            wind_kt = float(int(w_match.group(2)))
            if dir_tok != "VRB":
                wind_dir = float(int(dir_tok))
        wind_u, wind_v = wind_speed_dir_to_uv(wind_kt, wind_dir)

        cloud_cover = 0.0
        for code, fraction in cls._SKY_COVER_MAP.items():
            if re.search(rf"\b{code}(?:\d{{3}})?\b", raw_metar):
                cloud_cover = max(cloud_cover, fraction)

        pressure_hpa = cls.parse_pressure_hpa(raw_metar)
        if pressure_hpa is None:
            pressure_hpa = 1013.25

        parsed_tendency = cls.parse_pressure_tendency_3h(raw_metar)
        resolved_tendency = (
            parsed_tendency
            if parsed_tendency is not None
            else (pressure_tendency_3h if pressure_tendency_3h is not None else 0.0)
        )

        return LiveSensorReading(
            station_id=station_id,
            observed_at=observed_at or datetime.now(UTC),
            actual_value=round(celsius_to_fahrenheit(temp_c), 2),
            recent_values=list(recent_values or []),
            covariates={
                "cloud_cover": cloud_cover,
                "dewpoint": round(celsius_to_fahrenheit(dew_c), 2),
                "wind_speed": wind_kt,
                "wind_u": wind_u,
                "wind_v": wind_v,
                "solar_flux": max(0.0, 1.0 - cloud_cover),
                "pressure_hpa": pressure_hpa,
                "pressure_tendency_3h": round(float(resolved_tendency), 2),
            },
        )

    @staticmethod
    def _parse_signed_int(token: str) -> float:
        if token.startswith("M"):
            return -float(int(token[1:]))
        return float(int(token))


@dataclass(frozen=True)
class SyntheticDataset:
    """Synthetic historical events with non-Gaussian daytime right-tail skew."""

    snapshots: list[FeatureSnapshot]
    realized_values: np.ndarray
    realized_deltas: np.ndarray
    benchmark_means: np.ndarray
    benchmark_stds: np.ndarray


class SyntheticWeatherGenerator:
    """Generates realistic hourly threshold-ladder events with skewed daytime regimes.

    Models the exact dynamics described in the reference strategy:
    - Daytime heating exhibits positive right-tail skewness when live skies are clearer
      than the baseline NWP model expects (`disagreement_cloud_cover < 0`).
    - Nighttime cooling is approximately symmetric/Gaussian.
    - An independent external benchmark (NBM-like) has wider uncertainty (`sigma`) but
      imperfectly correlated errors, making log-odds ensembling strictly superior.
    """

    def __init__(self, station_id: str = "KLAX", seed: int = 42) -> None:
        self.station_id = station_id
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        n_events: int = 400,
        start_time: datetime | None = None,
    ) -> SyntheticDataset:
        start = start_time or datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
        coords = KNOWN_STATION_COORDS.get(self.station_id.upper(), (33.9425, -118.4081))
        lat, lon = coords

        snapshots: list[FeatureSnapshot] = []
        realized_values = np.zeros(n_events, dtype=np.float64)
        realized_deltas = np.zeros(n_events, dtype=np.float64)
        benchmark_means = np.zeros(n_events, dtype=np.float64)
        benchmark_stds = np.zeros(n_events, dtype=np.float64)

        for i in range(n_events):
            target_time = start + timedelta(hours=i + 1)
            solar_elev, local_solar_hour = solar_geometry(target_time, lat, lon)
            is_day = solar_elev > 0.0

            # Diurnal baseline cycle aligned to local solar hour
            base_temp = 70.0 + 9.0 * math.sin(2.0 * math.pi * (local_solar_hour - 8.0) / 24.0)
            live_temp = round(float(base_temp + self.rng.normal(0.0, 1.5)), 2)
            hrrr_current = float(live_temp + self.rng.normal(0.0, 0.9))

            diurnal_slope = 1.6 * math.cos(2.0 * math.pi * (local_solar_hour - 8.0) / 24.0)
            hrrr_target = float(hrrr_current + diurnal_slope + self.rng.normal(0.0, 0.5))

            live_cloud = float(np.clip(self.rng.beta(2.0, 2.5), 0.0, 1.0))
            hrrr_cloud = float(np.clip(live_cloud + self.rng.normal(0.0, 0.25), 0.0, 1.0))
            hrrr_target_cloud = float(np.clip(hrrr_cloud + self.rng.normal(0.0, 0.12), 0.0, 1.0))
            cloud_disagreement = live_cloud - hrrr_cloud  # negative => sunnier than HRRR thinks

            live_dew = float(live_temp - self.rng.uniform(4.0, 16.0))
            hrrr_dew = float(live_dew + self.rng.normal(0.0, 1.2))
            hrrr_target_dew = float(hrrr_dew + self.rng.normal(0.0, 0.5))

            live_wind = float(max(0.0, self.rng.normal(8.0, 3.0)))
            live_wdir = float(self.rng.uniform(0.0, 360.0))
            live_u, live_v = wind_speed_dir_to_uv(live_wind, live_wdir)

            hrrr_wind = float(max(0.0, live_wind + self.rng.normal(0.0, 2.0)))
            hrrr_wdir = (live_wdir + float(self.rng.normal(0.0, 20.0))) % 360.0
            hrrr_u, hrrr_v = wind_speed_dir_to_uv(hrrr_wind, hrrr_wdir)

            hrrr_target_wind = float(max(0.0, hrrr_wind + self.rng.normal(0.0, 1.2)))
            hrrr_target_wdir = (hrrr_wdir + float(self.rng.normal(0.0, 15.0))) % 360.0
            hrrr_target_u, hrrr_target_v = wind_speed_dir_to_uv(
                hrrr_target_wind, hrrr_target_wdir
            )

            live_pres = float(1013.25 + self.rng.normal(0.0, 4.0))
            hrrr_pres = float(live_pres + self.rng.normal(0.0, 0.8))
            hrrr_target_pres = float(hrrr_pres + self.rng.normal(0.0, 0.5))
            pres_tendency_3h = float(self.rng.normal(0.0, 1.2))

            # True data-generating process for hourly delta:
            # Incorporates baseline delta + live-vs-HRRR correction + skewed daytime solar burst
            temp_disagreement = live_temp - hrrr_current
            latent_shift = (
                0.70 * (hrrr_target - hrrr_current)
                + 0.35 * temp_disagreement
                - (1.4 if is_day else 0.25) * cloud_disagreement
            )
            if is_day and cloud_disagreement < -0.15:
                # Skewed right tail during unexpected clear-sky daytime heating
                noise = float(self.rng.exponential(scale=1.1) - 0.6)
            else:
                noise = float(self.rng.normal(0.0, 0.95))

            raw_delta = latent_shift + noise
            realized_delta = float(np.clip(round(raw_delta), -4, 5))
            realized_val = live_temp + realized_delta

            # Independent benchmark (NBM): wider sigma, partially independent signal
            shared_regime_signal = 0.45 * latent_shift + float(self.rng.normal(0.0, 0.65))
            nbm_mean = live_temp + shared_regime_signal
            nbm_std = float(self.rng.uniform(1.3, 2.0))

            recent = [
                float(live_temp - 2.0 * diurnal_slope + self.rng.normal(0.0, 0.6)),
                float(live_temp - 1.0 * diurnal_slope + self.rng.normal(0.0, 0.5)),
            ]

            event_id = f"KXTEMP-{self.station_id}-{target_time.strftime('%y%b%d-%H').upper()}"
            snapshot = FeatureSnapshot(
                event_id=event_id,
                station_id=self.station_id,
                target_time=target_time,
                latitude=lat,
                longitude=lon,
                baseline=BaselineForecast(
                    source="hrrr",
                    issued_at=target_time - timedelta(hours=1, minutes=5),
                    current_value_forecast=hrrr_current,
                    target_value_forecast=hrrr_target,
                    forecast_std=1.0,
                    covariates={
                        "cloud_cover": hrrr_cloud,
                        "dewpoint": hrrr_dew,
                        "wind_speed": hrrr_wind,
                        "wind_u": hrrr_u,
                        "wind_v": hrrr_v,
                        "solar_flux": max(0.0, 1.0 - hrrr_cloud) if is_day else 0.0,
                        "pressure_hpa": round(hrrr_pres, 2),
                    },
                    target_covariates={
                        "cloud_cover": hrrr_target_cloud,
                        "dewpoint": hrrr_target_dew,
                        "wind_speed": hrrr_target_wind,
                        "wind_u": hrrr_target_u,
                        "wind_v": hrrr_target_v,
                        "solar_flux": max(0.0, 1.0 - hrrr_target_cloud) if is_day else 0.0,
                        "pressure_hpa": round(hrrr_target_pres, 2),
                    },
                ),
                live=LiveSensorReading(
                    station_id=self.station_id,
                    observed_at=target_time - timedelta(hours=1, minutes=1),
                    actual_value=float(live_temp),
                    recent_values=recent,
                    covariates={
                        "cloud_cover": live_cloud,
                        "dewpoint": live_dew,
                        "wind_speed": live_wind,
                        "wind_u": live_u,
                        "wind_v": live_v,
                        "solar_flux": max(0.0, 1.0 - live_cloud) if is_day else 0.0,
                        "pressure_hpa": round(live_pres, 2),
                        "pressure_tendency_3h": round(pres_tendency_3h, 2),
                    },
                ),
            )
            snapshots.append(snapshot)
            realized_values[i] = realized_val
            realized_deltas[i] = realized_delta
            benchmark_means[i] = nbm_mean
            benchmark_stds[i] = nbm_std

        return SyntheticDataset(
            snapshots=snapshots,
            realized_values=realized_values,
            realized_deltas=realized_deltas,
            benchmark_means=benchmark_means,
            benchmark_stds=benchmark_stds,
        )

"""Historical weather dataset loaders (IEM ASOS METAR archive + Open-Meteo historical HRRR/NBM).

Builds aligned chronological FeatureSnapshots and realized hourly temperature deltas for
training per-station models on real historical weather archives rather than synthetic data.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np

from src.data.features import (
    BaselineForecast,
    FeatureSnapshot,
    LiveSensorReading,
    wind_speed_dir_to_uv,
)
from src.data.feeds import METARParser, inhg_to_hpa
from src.data.live_feeds import (
    DEFAULT_HTTP_HEADERS,
    WeatherStation,
    _parse_iso_utc,
    aggregate_basket_readings,
    resolve_station,
)

logger = logging.getLogger(__name__)

IEM_ASOS_ARCHIVE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

_SKY_COVER_MAP: dict[str, float] = {
    "SKC": 0.0,
    "CLR": 0.0,
    "FEW": 0.25,
    "SCT": 0.50,
    "BKN": 0.75,
    "OVC": 1.0,
    "VV": 1.0,
}


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"M", "NULL", "NONE", "NAN"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _floor_hour_utc(dt: datetime) -> datetime:
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.replace(minute=0, second=0, microsecond=0)


def _nearest_hour_utc(dt: datetime) -> datetime:
    """Round an observation timestamp (e.g., :53 METAR) to its nearest top-of-hour UTC."""
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    floored = utc_dt.replace(minute=0, second=0, microsecond=0)
    if utc_dt.minute >= 30:
        return floored + timedelta(hours=1)
    return floored


@dataclass(frozen=True)
class HistoricalWeatherDataset:
    """Aligned real-world historical hourly dataset for a single weather station."""

    station_id: str
    snapshots: list[FeatureSnapshot]
    realized_values: np.ndarray
    realized_deltas: np.ndarray
    benchmark_means: np.ndarray
    benchmark_stds: np.ndarray


class IEMHistoricalASOSClient:
    """Async client fetching archived hourly METAR observations from IEM ASOS CSV endpoint."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = IEM_ASOS_ARCHIVE_URL,
        timeout: float = 30.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    @staticmethod
    def _iem_station_code(icao: str) -> str:
        code = icao.strip().upper()
        # IEM ASOS uses 3-letter FAA IDs for CONUS K-prefixed stations (e.g. KLAX -> LAX)
        if len(code) == 4 and code.startswith("K"):
            return code[1:]
        return code

    async def fetch_observations(
        self,
        station_id: str,
        start_date: date,
        end_date: date,
    ) -> dict[datetime, LiveSensorReading]:
        """Download and parse hourly METAR readings indexed by nearest UTC hour."""
        end_exclusive = end_date + timedelta(days=1)
        params = {
            "station": self._iem_station_code(station_id),
            "data": "tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,metar",
            "year1": str(start_date.year),
            "month1": str(start_date.month),
            "day1": str(start_date.day),
            "year2": str(end_exclusive.year),
            "month2": str(end_exclusive.month),
            "day2": str(end_exclusive.day),
            "tz": "Etc/UTC",
            "format": "onlycomma",
            "latlon": "no",
            "elev": "no",
            "missing": "M",
            "trace": "T",
            "direct": "no",
            "report_type": "3",
        }
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.get(self.base_url, params=params)
                else:
                    async with httpx.AsyncClient(
                        timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
                    ) as client:
                        resp = await client.get(self.base_url, params=params)
                resp.raise_for_status()
                return self.parse_asos_csv(resp.text, station_id=station_id.upper())
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in (429, 500, 502, 503, 504)
                ):
                    raise
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    @classmethod
    def parse_asos_csv(
        cls,
        csv_text: str,
        station_id: str,
    ) -> dict[datetime, LiveSensorReading]:
        """Parse IEM ASOS CSV into hourly-indexed LiveSensorReadings with lags & 3h tendency."""
        lines = [
            line for line in csv_text.splitlines() if line.strip() and not line.startswith("#")
        ]
        if not lines:
            return {}

        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        by_hour: dict[datetime, tuple[float, LiveSensorReading]] = {}

        for row in reader:
            valid_raw = row.get("valid")
            if not valid_raw:
                continue
            try:
                obs_dt = _parse_iso_utc(valid_raw.replace(" ", "T"))
            except ValueError:
                continue

            hour_key = _nearest_hour_utc(obs_dt)
            dist_sec = abs((obs_dt - hour_key).total_seconds())
            if dist_sec > 1800.0:
                continue

            reading: LiveSensorReading | None = None
            raw_metar = (row.get("metar") or "").strip()
            if raw_metar and raw_metar.upper() != "M":
                try:
                    reading = METARParser.parse_reading(
                        raw_metar,
                        station_id=station_id,
                        observed_at=obs_dt,
                    )
                except ValueError:
                    reading = None

            if reading is None:
                tmpf = _parse_float(row.get("tmpf"))
                if tmpf is None:
                    continue
                dwpf = _parse_float(row.get("dwpf"))
                sknt = _parse_float(row.get("sknt")) or 0.0
                drct = _parse_float(row.get("drct"))
                wind_u, wind_v = wind_speed_dir_to_uv(sknt, drct)

                mslp = _parse_float(row.get("mslp"))
                alti = _parse_float(row.get("alti"))
                if mslp is not None:
                    pressure_hpa = round(mslp, 2)
                elif alti is not None:
                    pressure_hpa = round(inhg_to_hpa(alti), 2)
                else:
                    pressure_hpa = 1013.25

                cloud_cover = 0.0
                for col in ("skyc1", "skyc2", "skyc3"):
                    code = (row.get(col) or "").strip().upper()
                    cloud_cover = max(cloud_cover, _SKY_COVER_MAP.get(code, 0.0))

                reading = LiveSensorReading(
                    station_id=station_id,
                    observed_at=obs_dt,
                    actual_value=round(tmpf, 2),
                    recent_values=[],
                    covariates={
                        "cloud_cover": cloud_cover,
                        "dewpoint": round(dwpf, 2) if dwpf is not None else round(tmpf - 10.0, 2),
                        "wind_speed": round(sknt, 2),
                        "wind_u": wind_u,
                        "wind_v": wind_v,
                        "solar_flux": max(0.0, 1.0 - cloud_cover),
                        "pressure_hpa": pressure_hpa,
                        "pressure_tendency_3h": 0.0,
                    },
                )

            existing = by_hour.get(hour_key)
            if existing is None or dist_sec < existing[0]:
                by_hour[hour_key] = (dist_sec, reading)

        # Backfill chronological lag temperatures and 3-hour pressure tendency
        sorted_hours = sorted(by_hour.keys())
        enriched: dict[datetime, LiveSensorReading] = {}
        for hr in sorted_hours:
            _, rec = by_hour[hr]
            lags: list[float] = []
            for offset in (3, 2, 1):
                prior = by_hour.get(hr - timedelta(hours=offset))
                if prior is not None:
                    lags.append(prior[1].actual_value)

            covs = dict(rec.covariates)
            if covs.get("pressure_tendency_3h", 0.0) == 0.0:
                prior_3h = by_hour.get(hr - timedelta(hours=3))
                if prior_3h is not None:
                    p_now = covs.get("pressure_hpa")
                    p_prev = prior_3h[1].covariates.get("pressure_hpa")
                    if p_now is not None and p_prev is not None:
                        covs["pressure_tendency_3h"] = round(p_now - p_prev, 2)

            enriched[hr] = rec.model_copy(update={"recent_values": lags, "covariates": covs})

        return enriched


class OpenMeteoHistoricalForecastClient:
    """Async client fetching archived hourly HRRR & NBM forecasts from Open-Meteo."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPEN_METEO_HISTORICAL_FORECAST_URL,
        timeout: float = 30.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def fetch_hourly_forecasts(
        self,
        station: WeatherStation,
        start_date: date,
        end_date: date,
    ) -> tuple[dict[datetime, tuple[float, dict[str, float]]], dict[datetime, float]]:
        """Return (hrrr_by_hour, nbm_temp_by_hour) for [start_date, end_date]."""
        params = {
            "latitude": f"{station.latitude:.4f}",
            "longitude": f"{station.longitude:.4f}",
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": (
                "temperature_2m,cloud_cover,dew_point_2m,wind_speed_10m,"
                "wind_direction_10m,shortwave_radiation,pressure_msl"
            ),
            "models": "ncep_hrrr_conus,ncep_nbm_conus",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "kn",
            "timezone": "GMT",
        }
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        return self.parse_historical_payload(resp.json())

    @classmethod
    def parse_historical_payload(
        cls,
        payload: dict[str, object],
    ) -> tuple[dict[datetime, tuple[float, dict[str, float]]], dict[datetime, float]]:
        """Parse Open-Meteo historical hourly payload into HRRR and NBM dicts by UTC hour."""
        hourly = payload.get("hourly")
        if not isinstance(hourly, dict):
            raise ValueError("Historical forecast payload missing 'hourly' object")
        raw_times = hourly.get("time", [])
        if not isinstance(raw_times, list) or not raw_times:
            raise ValueError("Historical forecast payload missing 'time' series")

        hrrr_temps = hourly.get("temperature_2m_ncep_hrrr_conus") or hourly.get("temperature_2m")
        nbm_temps = hourly.get("temperature_2m_ncep_nbm_conus")
        if not isinstance(hrrr_temps, list):
            raise ValueError("Historical forecast payload missing HRRR temperature series")

        def _val(
            keys: tuple[str, ...], idx: int, default: float = 0.0, scale: float = 1.0
        ) -> float:
            for key in keys:
                arr = hourly.get(key)
                if isinstance(arr, list) and idx < len(arr) and arr[idx] is not None:
                    return float(arr[idx]) * scale
            return default

        def _opt(keys: tuple[str, ...], idx: int) -> float | None:
            for key in keys:
                arr = hourly.get(key)
                if isinstance(arr, list) and idx < len(arr) and arr[idx] is not None:
                    return float(arr[idx])
            return None

        hrrr_by_hour: dict[datetime, tuple[float, dict[str, float]]] = {}
        nbm_by_hour: dict[datetime, float] = {}

        for idx, raw_t in enumerate(raw_times):
            dt = _floor_hour_utc(_parse_iso_utc(str(raw_t)))
            if idx < len(hrrr_temps) and hrrr_temps[idx] is not None:
                temp = float(hrrr_temps[idx])
                cloud = _val(("cloud_cover_ncep_hrrr_conus", "cloud_cover"), idx, 0.0, scale=0.01)
                dewp = _val(
                    ("dew_point_2m_ncep_hrrr_conus", "dew_point_2m"), idx, default=temp - 10.0
                )
                wspd = _val(("wind_speed_10m_ncep_hrrr_conus", "wind_speed_10m"), idx, 0.0)
                wdir = _opt(("wind_direction_10m_ncep_hrrr_conus", "wind_direction_10m"), idx)
                wu, wv = wind_speed_dir_to_uv(wspd, wdir)
                sw = _val(
                    ("shortwave_radiation_ncep_hrrr_conus", "shortwave_radiation"), idx, 0.0
                )
                solar = min(1.0, max(0.0, sw / 900.0)) if sw > 0 else max(0.0, 1.0 - cloud)
                pres = _val(
                    (
                        "pressure_msl_ncep_hrrr_conus",
                        "surface_pressure_ncep_hrrr_conus",
                        "pressure_msl",
                        "surface_pressure",
                    ),
                    idx,
                    default=1013.25,
                )
                hrrr_by_hour[dt] = (
                    round(temp, 2),
                    {
                        "cloud_cover": round(cloud, 3),
                        "dewpoint": round(dewp, 2),
                        "wind_speed": round(wspd, 2),
                        "wind_u": wu,
                        "wind_v": wv,
                        "solar_flux": round(solar, 3),
                        "pressure_hpa": round(pres, 2),
                    },
                )
            if isinstance(nbm_temps, list) and idx < len(nbm_temps) and nbm_temps[idx] is not None:
                nbm_by_hour[dt] = round(float(nbm_temps[idx]), 2)

        return hrrr_by_hour, nbm_by_hour


class HistoricalDatasetBuilder:
    """Aligns archived METAR observations with archived HRRR & NBM forecasts."""

    def __init__(
        self,
        asos_client: IEMHistoricalASOSClient | None = None,
        forecast_client: OpenMeteoHistoricalForecastClient | None = None,
        default_nbm_std: float = 1.6,
        strict_settlement_window_minutes: float = 15.0,
        station_pace_seconds: float = 0.3,
        min_basket_quorum_fraction: float = 0.8,
    ) -> None:
        self.asos_client = asos_client or IEMHistoricalASOSClient()
        self.forecast_client = forecast_client or OpenMeteoHistoricalForecastClient()
        self.default_nbm_std = float(default_nbm_std)
        self.strict_settlement_window_minutes = float(strict_settlement_window_minutes)
        self.station_pace_seconds = max(0.0, float(station_pace_seconds))
        self.min_basket_quorum_fraction = float(min_basket_quorum_fraction)

    @staticmethod
    def aggregate_hourly_basket(
        station_id: str,
        member_stations: Sequence[str],
        obs_by_member: Mapping[str, dict[datetime, LiveSensorReading]],
        min_quorum_fraction: float = 0.8,
    ) -> dict[datetime, LiveSensorReading]:
        """Build an equal-weighted composite hourly series requiring >= 80% basket quorum."""
        members = [s.strip().upper() for s in member_stations if s.strip()]
        if not members:
            return {}
        min_required = max(1, math.ceil(min_quorum_fraction * len(members)))
        normalized_obs = {k.strip().upper(): v for k, v in obs_by_member.items()}

        all_hours: set[datetime] = set()
        for member in members:
            all_hours.update(normalized_obs.get(member, {}).keys())

        raw_composite: dict[datetime, LiveSensorReading] = {}
        for hr in sorted(all_hours):
            present = {
                member: normalized_obs[member][hr]
                for member in members
                if member in normalized_obs and hr in normalized_obs[member]
            }
            if len(present) < min_required:
                continue
            raw_composite[hr] = aggregate_basket_readings(
                station_id=station_id,
                member_stations=members,
                readings_by_station=present,
                min_quorum_fraction=min_quorum_fraction,
            )

        # Backfill composite lag temperatures and 3-hour pressure tendency
        enriched: dict[datetime, LiveSensorReading] = {}
        for hr in sorted(raw_composite.keys()):
            rec = raw_composite[hr]
            lags: list[float] = []
            for offset in (3, 2, 1):
                prior = raw_composite.get(hr - timedelta(hours=offset))
                if prior is not None:
                    lags.append(prior.actual_value)

            covs = dict(rec.covariates)
            prior_3h = raw_composite.get(hr - timedelta(hours=3))
            if prior_3h is not None:
                p_now = covs.get("pressure_hpa")
                p_prev = prior_3h.covariates.get("pressure_hpa")
                if p_now is not None and p_prev is not None:
                    covs["pressure_tendency_3h"] = round(p_now - p_prev, 2)

            enriched[hr] = rec.model_copy(update={"recent_values": lags, "covariates": covs})

        return enriched

    async def build(
        self,
        station_or_series: str,
        start_date: date,
        end_date: date,
    ) -> HistoricalWeatherDataset:
        """Fetch and align hourly training examples for a station over [start_date, end_date]."""
        station = resolve_station(station_or_series)

        async def _fetch_obs() -> dict[datetime, LiveSensorReading]:
            if station.index_member_stations:
                obs_by_member: dict[str, dict[datetime, LiveSensorReading]] = {}
                for idx, member in enumerate(station.index_member_stations):
                    if idx > 0 and self.station_pace_seconds > 0.0:
                        await asyncio.sleep(self.station_pace_seconds)
                    try:
                        obs_by_member[member] = await self.asos_client.fetch_observations(
                            member, start_date, end_date
                        )
                    except Exception as exc:
                        logger.warning(
                            "Historical IEM ASOS fetch failed for basket member %s (%s): %s",
                            member,
                            station.station_id,
                            exc,
                        )
                        obs_by_member[member] = {}
                return self.aggregate_hourly_basket(
                    station_id=station.station_id,
                    member_stations=station.index_member_stations,
                    obs_by_member=obs_by_member,
                    min_quorum_fraction=self.min_basket_quorum_fraction,
                )
            return await self.asos_client.fetch_observations(
                station.station_id, start_date, end_date
            )

        obs_by_hour, (hrrr_by_hour, nbm_by_hour) = await asyncio.gather(
            _fetch_obs(),
            self.forecast_client.fetch_hourly_forecasts(station, start_date, end_date),
        )
        return self.align(
            station=station,
            obs_by_hour=obs_by_hour,
            hrrr_by_hour=hrrr_by_hour,
            nbm_by_hour=nbm_by_hour,
        )

    def align(
        self,
        station: WeatherStation,
        obs_by_hour: dict[datetime, LiveSensorReading],
        hrrr_by_hour: dict[datetime, tuple[float, dict[str, float]]],
        nbm_by_hour: dict[datetime, float],
    ) -> HistoricalWeatherDataset:
        """Join hourly live obs (t-1h), settlement obs (t), HRRR (t-1h, t), and NBM (t).

        Enforces strict temporal causality:
        - `live_obs.observed_at` must precede `target_hour` (no lookahead into settlement hour).
        - `settled_obs.observed_at` must lie within `strict_settlement_window_minutes` of
          `target_hour` (ensuring official top-of-hour `:53`/`:00` settlement METARs).
        """
        snapshots: list[FeatureSnapshot] = []
        realized_vals: list[float] = []
        realized_deltas: list[float] = []
        bench_means: list[float] = []
        bench_stds: list[float] = []
        max_settle_sec = self.strict_settlement_window_minutes * 60.0

        for target_hour in sorted(obs_by_hour.keys()):
            curr_hour = target_hour - timedelta(hours=1)
            live_obs = obs_by_hour.get(curr_hour)
            settled_obs = obs_by_hour.get(target_hour)
            hrrr_curr = hrrr_by_hour.get(curr_hour)
            hrrr_targ = hrrr_by_hour.get(target_hour)

            if live_obs is None or settled_obs is None or hrrr_curr is None or hrrr_targ is None:
                continue

            # Guard against lookahead and off-hour SPECI settlement contamination
            if live_obs.observed_at >= target_hour:
                continue
            if abs((settled_obs.observed_at - target_hour).total_seconds()) > max_settle_sec:
                continue

            curr_temp, curr_covs = hrrr_curr
            targ_temp, targ_covs = hrrr_targ
            nbm_mean = nbm_by_hour.get(target_hour, targ_temp)

            event_id = f"KXTEMP-{station.station_id}-{target_hour.strftime('%y%b%d-%H').upper()}"
            snapshot = FeatureSnapshot(
                event_id=event_id,
                station_id=station.station_id,
                target_time=target_hour,
                latitude=station.latitude,
                longitude=station.longitude,
                baseline=BaselineForecast(
                    source="noaa_hrrr_archive",
                    issued_at=curr_hour,
                    current_value_forecast=curr_temp,
                    target_value_forecast=targ_temp,
                    forecast_std=1.0,
                    covariates=curr_covs,
                    target_covariates=targ_covs,
                ),
                live=live_obs,
            )
            snapshots.append(snapshot)
            realized_vals.append(settled_obs.actual_value)
            realized_deltas.append(settled_obs.actual_value - live_obs.actual_value)
            bench_means.append(nbm_mean)
            bench_stds.append(self.default_nbm_std)

        return HistoricalWeatherDataset(
            station_id=station.station_id,
            snapshots=snapshots,
            realized_values=np.asarray(realized_vals, dtype=np.float64),
            realized_deltas=np.asarray(realized_deltas, dtype=np.float64),
            benchmark_means=np.asarray(bench_means, dtype=np.float64),
            benchmark_stds=np.asarray(bench_stds, dtype=np.float64),
        )

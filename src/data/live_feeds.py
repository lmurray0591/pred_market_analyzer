"""Live public (zero-auth) NOAA weather & forecast loaders for real-time dry-run sniping.

Integrates three official/public weather feeds:
1. AviationWeather.gov METAR JSON API (`aviationweather.gov/api/data/metar`) for live
   station observations + recent hourly temperature lags.
2. Open-Meteo NOAA HRRR CONUS & NBM CONUS API (`api.open-meteo.com/v1/forecast`) for
   baseline HRRR covariates (temperature, cloud cover, dewpoint, wind, solar flux) and
   NBM point forecasts.
3. Iowa Environmental Mesonet (IEM) NOAA NBM MOS API (`mesonet.agron.iastate.edu/api/1/mos.json`)
   for NOAA NBM hourly temperature mean (`tmp`) and uncertainty (`tsd` standard deviation).
"""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.data.features import (
    BaselineForecast,
    FeatureSnapshot,
    LiveSensorReading,
    wind_speed_dir_to_uv,
)
from src.data.feeds import DataFeed, METARParser, celsius_to_fahrenheit
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMHourlyEntry

logger = logging.getLogger(__name__)

AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
IEM_MOS_URL = "https://mesonet.agron.iastate.edu/api/1/mos.json"
IEM_CURRENT_URL = "https://mesonet.agron.iastate.edu/json/current.py"

IEM_STATION_NETWORKS: dict[str, str] = {
    "KLAX": "CA_ASOS",
    "KNYC": "NY_ASOS",
    "KORD": "IL_ASOS",
    "KMDW": "IL_ASOS",
    "KMIA": "FL_ASOS",
    "KAUS": "TX_ASOS",
    "KDCA": "VA_ASOS",
    "KBOS": "MA_ASOS",
}

DEFAULT_HTTP_HEADERS = {"User-Agent": "pred-market-analyzer/0.1 (probabilistic-research)"}


class WeatherStation(BaseModel):
    """Metadata mapping an ICAO weather station to its coordinates and Kalshi series."""

    model_config = ConfigDict(frozen=True)

    station_id: str = Field(..., min_length=3, max_length=5)
    name: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    kalshi_hourly_series: str
    kalshi_daily_high_series: str = ""
    daily_cli_station_id: str | None = None
    index_member_stations: tuple[str, ...] = ()


DEFAULT_STATIONS: dict[str, WeatherStation] = {
    "KLAX": WeatherStation(
        station_id="KLAX",
        name="Coastal Los Angeles (LAX)",
        latitude=33.9425,
        longitude=-118.4081,
        kalshi_hourly_series="KXTEMPLAXHS",
        kalshi_daily_high_series="KXHIGHLAX",
        index_member_stations=("KHHR", "KLAX", "KSMO", "KLGB", "KSNA"),
    ),
    "KNYC": WeatherStation(
        station_id="KNYC",
        name="New York City (Central Park)",
        latitude=40.7789,
        longitude=-73.9692,
        kalshi_hourly_series="KXTEMPNYCHS",
        kalshi_daily_high_series="KXHIGHNY",
        index_member_stations=("KLGA", "KEWR", "KTEB", "KCDW", "KHPN", "KFRG", "KSMQ", "KISP"),
    ),
    "KORD": WeatherStation(
        station_id="KORD",
        name="Chicago Metro Area (O'Hare)",
        latitude=41.9742,
        longitude=-87.9073,
        kalshi_hourly_series="KXTEMPCHIHS",
        kalshi_daily_high_series="KXHIGHCHI",
        daily_cli_station_id="KMDW",
        index_member_stations=("KMDW", "KORD", "KPWK", "KDPA", "KARR"),
    ),
    "KMDW": WeatherStation(
        station_id="KMDW",
        name="Chicago Midway (MDW)",
        latitude=41.7868,
        longitude=-87.7522,
        kalshi_hourly_series="KXTEMPCHIHS",
        kalshi_daily_high_series="KXHIGHCHI",
        index_member_stations=("KMDW", "KORD", "KPWK", "KDPA", "KARR"),
    ),
    "KMIA": WeatherStation(
        station_id="KMIA",
        name="Miami International (MIA)",
        latitude=25.7959,
        longitude=-80.2870,
        kalshi_hourly_series="KXTEMPMIAH",
        kalshi_daily_high_series="KXHIGHMIA",
        index_member_stations=("KMIA", "KOPF", "KFLL", "KFXE", "KPMP"),
    ),
    "KAUS": WeatherStation(
        station_id="KAUS",
        name="Austin-Bergstrom (AUS)",
        latitude=30.1975,
        longitude=-97.6664,
        kalshi_hourly_series="KXTEMPAUSH",
        kalshi_daily_high_series="KXHIGHAUS",
    ),
    "KDCA": WeatherStation(
        station_id="KDCA",
        name="Washington Reagan (DCA)",
        latitude=38.8512,
        longitude=-77.0402,
        kalshi_hourly_series="KXTEMPDCH",
        kalshi_daily_high_series="KXHIGHDC",
    ),
    "KBOS": WeatherStation(
        station_id="KBOS",
        name="Boston Logan (BOS)",
        latitude=42.3656,
        longitude=-71.0096,
        kalshi_hourly_series="KXTEMPBOSH",
        kalshi_daily_high_series="KXHIGHBOS",
    ),
}

SERIES_TO_STATION: dict[str, WeatherStation] = {
    **{st.kalshi_hourly_series: st for st in DEFAULT_STATIONS.values()},
    **{st.kalshi_daily_high_series: st for st in DEFAULT_STATIONS.values() if st.kalshi_daily_high_series},
}


def resolve_station(station_or_series: str) -> WeatherStation:
    """Resolve either an ICAO station code (e.g., 'KLAX') or Kalshi series (e.g., 'KXTEMPLAXHS')."""
    key = station_or_series.strip().upper()
    if key in DEFAULT_STATIONS:
        return DEFAULT_STATIONS[key]
    if key in SERIES_TO_STATION:
        return SERIES_TO_STATION[key]
    known = sorted([*DEFAULT_STATIONS.keys(), *SERIES_TO_STATION.keys()])
    raise KeyError(f"Unknown station or series '{station_or_series}'. Known values: {known}")


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _cloud_fraction_from_awc(clouds: list[dict[str, object]] | None) -> float:
    cover_map = {"CLR": 0.0, "SKC": 0.0, "FEW": 0.25, "SCT": 0.50, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}
    if not clouds:
        return 0.0
    return max(
        (cover_map.get(str(layer.get("cover", "")).upper(), 0.0) for layer in clouds),
        default=0.0,
    )


def aggregate_basket_readings(
    station_id: str,
    member_stations: Sequence[str],
    readings_by_station: Mapping[str, LiveSensorReading],
    min_quorum_fraction: float = 0.8,
) -> LiveSensorReading:
    """Compute an equal-weighted Kalshi Weather Index composite reading across member stations."""
    members = [s.strip().upper() for s in member_stations if s.strip()]
    if not members:
        raise ValueError(f"Empty member station basket for {station_id}")
    min_required = max(1, math.ceil(min_quorum_fraction * len(members)))
    normalized_map = {k.strip().upper(): v for k, v in readings_by_station.items()}
    available = [normalized_map[m] for m in members if m in normalized_map]
    if len(available) < min_required:
        raise ValueError(
            f"Insufficient Weather Index basket quorum for {station_id}: "
            f"{len(available)}/{len(members)} stations reporting (need >= {min_required})"
        )

    avg_actual = round(sum(r.actual_value for r in available) / len(available), 2)

    ts_list = [
        (
            r.observed_at.replace(tzinfo=UTC)
            if r.observed_at.tzinfo is None
            else r.observed_at.astimezone(UTC)
        ).timestamp()
        for r in available
    ]
    median_obs_at = datetime.fromtimestamp(float(statistics.median(ts_list)), tz=UTC)

    # Element-wise average of recent lag values aligned from the most recent reading
    max_lags = max((len(r.recent_values) for r in available), default=0)
    avg_recent: list[float] = []
    for offset in range(max_lags, 0, -1):
        vals = [r.recent_values[-offset] for r in available if len(r.recent_values) >= offset]
        if vals:
            avg_recent.append(round(sum(vals) / len(vals), 2))

    # Element-wise average of all numeric covariates present across reporting stations
    cov_keys: set[str] = set()
    for r in available:
        cov_keys.update(r.covariates.keys())
    avg_covs: dict[str, float] = {}
    for key in sorted(cov_keys):
        c_vals = [float(r.covariates[key]) for r in available if key in r.covariates]
        if c_vals:
            avg_covs[key] = round(sum(c_vals) / len(c_vals), 3)

    return LiveSensorReading(
        station_id=station_id.strip().upper(),
        observed_at=median_obs_at,
        actual_value=avg_actual,
        recent_values=avg_recent,
        covariates=avg_covs,
    )


class AviationWeatherMETARClient:
    """Async client for NOAA AviationWeather.gov public METAR JSON observations."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = AWC_METAR_URL,
        timeout: float = 10.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def _fetch_raw_records(self, ids_csv: str, hours: int = 6) -> list[dict[str, object]]:
        params = {"ids": ids_csv, "hours": str(hours), "format": "json"}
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
                records = resp.json()
                if not isinstance(records, list):
                    return []
                return [r for r in records if isinstance(r, dict)]
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code < 500
                ):
                    raise
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    async def fetch_latest(self, station_id: str, hours: int = 6) -> LiveSensorReading:
        """Fetch latest METAR reading plus recent chronological temperatures for lag features."""
        records = await self._fetch_raw_records(station_id.upper(), hours=hours)
        if not records:
            raise ValueError(f"No METAR records returned by AviationWeather for {station_id}")
        return self.parse_awc_records(records, station_id=station_id.upper())

    async def fetch_basket_readings(
        self,
        station_ids: Sequence[str],
        hours: int = 6,
    ) -> dict[str, LiveSensorReading]:
        """Fetch latest METAR readings for all `station_ids` in a single batched HTTP request."""
        members = [s.strip().upper() for s in station_ids if s.strip()]
        if not members:
            return {}
        records = await self._fetch_raw_records(",".join(members), hours=hours)
        grouped: dict[str, list[dict[str, object]]] = {}
        for rec in records:
            icao = str(rec.get("icaoId") or rec.get("station") or "").strip().upper()
            if icao:
                grouped.setdefault(icao, []).append(rec)

        readings: dict[str, LiveSensorReading] = {}
        for st in members:
            recs = grouped.get(st)
            if not recs:
                continue
            try:
                readings[st] = self.parse_awc_records(recs, station_id=st)
            except ValueError as exc:
                logger.debug("Skipping unparseable AWC METAR records for %s: %s", st, exc)
        return readings

    async def fetch_basket_latest(
        self,
        station_ids: Sequence[str],
        hours: int = 6,
        composite_station_id: str | None = None,
        min_quorum_fraction: float = 0.8,
    ) -> LiveSensorReading:
        """Fetch and aggregate an equal-weighted Weather Index composite in one HTTP request."""
        members = [s.strip().upper() for s in station_ids if s.strip()]
        if not members:
            raise ValueError("station_ids must be non-empty")
        readings = await self.fetch_basket_readings(members, hours=hours)
        target_id = composite_station_id.strip().upper() if composite_station_id else members[0]
        return aggregate_basket_readings(
            station_id=target_id,
            member_stations=members,
            readings_by_station=readings,
            min_quorum_fraction=min_quorum_fraction,
        )

    @classmethod
    def parse_awc_records(
        cls,
        records: list[dict[str, object]],
        station_id: str,
    ) -> LiveSensorReading:
        """Parse chronological AviationWeather JSON list into a LiveSensorReading with lags."""

        def _obs_ts(rec: dict[str, object]) -> float:
            obs_time = rec.get("obsTime")
            if isinstance(obs_time, (int, float)):
                return float(obs_time)
            report = rec.get("reportTime")
            if isinstance(report, str):
                return _parse_iso_utc(report).timestamp()
            return 0.0

        def _record_pressure_hpa(rec: dict[str, object]) -> float | None:
            altim = rec.get("altim")
            if isinstance(altim, (int, float)) and float(altim) > 500.0:
                return round(float(altim), 2)
            raw_str = rec.get("rawOb")
            if isinstance(raw_str, str) and raw_str.strip():
                return METARParser.parse_pressure_hpa(raw_str)
            return None

        ordered = sorted(records, key=_obs_ts)
        latest = ordered[-1]

        recent_temps_f: list[float] = []
        for rec in ordered[:-1]:
            t_c = rec.get("temp")
            if isinstance(t_c, (int, float)):
                recent_temps_f.append(round(celsius_to_fahrenheit(float(t_c)), 2))

        observed_ts = _obs_ts(latest)
        observed_at = (
            datetime.fromtimestamp(observed_ts, tz=UTC) if observed_ts > 0 else datetime.now(UTC)
        )

        # Compute 3-hour barometric tendency from historical METAR window if available
        latest_pres = _record_pressure_hpa(latest)
        pressure_tendency_3h: float | None = None
        if latest_pres is not None and observed_ts > 0 and len(ordered) >= 2:
            target_prior_ts = observed_ts - 3.0 * 3600.0
            best_prior_pres: float | None = None
            best_prior_diff = float("inf")
            for rec in ordered[:-1]:
                rec_ts = _obs_ts(rec)
                if rec_ts <= 0 or (observed_ts - rec_ts) < 1800.0:
                    continue
                p_val = _record_pressure_hpa(rec)
                if p_val is None:
                    continue
                diff = abs(rec_ts - target_prior_ts)
                if diff < best_prior_diff:
                    best_prior_diff = diff
                    best_prior_pres = p_val
            if best_prior_pres is not None:
                pressure_tendency_3h = round(latest_pres - best_prior_pres, 2)

        # Prefer high-precision METAR rawOb T-group when available
        raw_ob = latest.get("rawOb")
        if isinstance(raw_ob, str) and raw_ob.strip():
            try:
                return METARParser.parse_reading(
                    raw_ob,
                    station_id=station_id,
                    observed_at=observed_at,
                    recent_values=recent_temps_f[-4:],
                    pressure_tendency_3h=pressure_tendency_3h,
                )
            except ValueError:
                pass

        temp_c = latest.get("temp")
        if not isinstance(temp_c, (int, float)):
            raise ValueError(f"METAR record missing numeric temp for {station_id}: {latest}")
        dewp_c = latest.get("dewp")
        wspd = latest.get("wspd")
        wdir = latest.get("wdir")
        wind_kt = float(wspd) if isinstance(wspd, (int, float)) else 0.0
        wind_dir = float(wdir) if isinstance(wdir, (int, float)) else None
        wind_u, wind_v = wind_speed_dir_to_uv(wind_kt, wind_dir)
        clouds_raw = latest.get("clouds")
        cloud_frac = _cloud_fraction_from_awc(clouds_raw if isinstance(clouds_raw, list) else None)

        return LiveSensorReading(
            station_id=station_id,
            observed_at=observed_at,
            actual_value=round(celsius_to_fahrenheit(float(temp_c)), 2),
            recent_values=recent_temps_f[-4:],
            covariates={
                "cloud_cover": cloud_frac,
                "dewpoint": (
                    round(celsius_to_fahrenheit(float(dewp_c)), 2)
                    if isinstance(dewp_c, (int, float))
                    else round(celsius_to_fahrenheit(float(temp_c)) - 10.0, 2)
                ),
                "wind_speed": wind_kt,
                "wind_u": wind_u,
                "wind_v": wind_v,
                "solar_flux": max(0.0, 1.0 - cloud_frac),
                "pressure_hpa": latest_pres if latest_pres is not None else 1013.25,
                "pressure_tendency_3h": (
                    pressure_tendency_3h if pressure_tendency_3h is not None else 0.0
                ),
            },
        )


class OpenMeteoNOAAModelClient:
    """Async client fetching NOAA HRRR CONUS & NBM CONUS hourly grids via Open-Meteo (zero-auth)."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPEN_METEO_URL,
        timeout: float = 10.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def fetch_hrrr_and_nbm(
        self,
        station: WeatherStation,
        current_time: datetime,
        target_time: datetime,
    ) -> tuple[BaselineForecast, float | None]:
        """Fetch aligned HRRR BaselineForecast and optional NBM target-hour temperature (°F)."""
        params = {
            "latitude": f"{station.latitude:.4f}",
            "longitude": f"{station.longitude:.4f}",
            "hourly": (
                "temperature_2m,cloud_cover,dew_point_2m,wind_speed_10m,"
                "wind_direction_10m,shortwave_radiation,pressure_msl"
            ),
            "models": "ncep_hrrr_conus,ncep_nbm_conus",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "kn",
            "timezone": "GMT",
            "forecast_days": "2",
        }
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        payload = resp.json()
        return self.parse_open_meteo_payload(
            payload, current_time=current_time, target_time=target_time
        )

    @staticmethod
    def _nearest_valid_index(
        times: list[datetime],
        values: list[float | None],
        query_time: datetime,
    ) -> int:
        best_idx = -1
        best_diff = float("inf")
        for idx, (ts, val) in enumerate(zip(times, values, strict=True)):
            if val is None:
                continue
            diff = abs((ts - query_time).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_idx = idx
        if best_idx < 0:
            raise ValueError("No non-null forecast values found in Open-Meteo response")
        return best_idx

    @classmethod
    def parse_open_meteo_payload(
        cls,
        payload: dict[str, object],
        current_time: datetime,
        target_time: datetime,
    ) -> tuple[BaselineForecast, float | None]:
        """Parse Open-Meteo hourly HRRR & NBM payload into BaselineForecast + NBM mean."""
        hourly = payload.get("hourly")
        if not isinstance(hourly, dict):
            raise ValueError("Open-Meteo payload missing 'hourly' object")

        raw_times = hourly.get("time", [])
        if not isinstance(raw_times, list) or not raw_times:
            raise ValueError("Open-Meteo payload missing hourly timestamps")
        times = [_parse_iso_utc(str(t)) for t in raw_times]

        hrrr_temps = hourly.get("temperature_2m_ncep_hrrr_conus") or hourly.get("temperature_2m")
        nbm_temps = hourly.get("temperature_2m_ncep_nbm_conus")
        if not isinstance(hrrr_temps, list):
            raise ValueError("Open-Meteo payload missing HRRR temperature_2m series")

        curr_idx = cls._nearest_valid_index(times, hrrr_temps, current_time)
        targ_idx = cls._nearest_valid_index(times, hrrr_temps, target_time)

        def _get_series_val(
            keys: tuple[str, ...], idx: int, default: float = 0.0, scale: float = 1.0
        ) -> float:
            for key in keys:
                series = hourly.get(key)
                if isinstance(series, list) and idx < len(series) and series[idx] is not None:
                    return float(series[idx]) * scale
            return default

        def _get_optional_val(keys: tuple[str, ...], idx: int) -> float | None:
            for key in keys:
                series = hourly.get(key)
                if isinstance(series, list) and idx < len(series) and series[idx] is not None:
                    return float(series[idx])
            return None

        def _extract_covariates(idx: int, ref_temp: float) -> dict[str, float]:
            cloud_frac = _get_series_val(
                ("cloud_cover_ncep_hrrr_conus", "cloud_cover"), idx, 0.0, scale=0.01
            )
            dewpoint = _get_series_val(
                ("dew_point_2m_ncep_hrrr_conus", "dew_point_2m"),
                idx,
                default=ref_temp - 10.0,
            )
            wind_kt = _get_series_val(
                ("wind_speed_10m_ncep_hrrr_conus", "wind_speed_10m"), idx, 0.0
            )
            wind_dir = _get_optional_val(
                ("wind_direction_10m_ncep_hrrr_conus", "wind_direction_10m"), idx
            )
            wind_u, wind_v = wind_speed_dir_to_uv(wind_kt, wind_dir)
            solar_wm2 = _get_series_val(
                ("shortwave_radiation_ncep_hrrr_conus", "shortwave_radiation"), idx, 0.0
            )
            solar_flux = (
                min(1.0, max(0.0, solar_wm2 / 900.0))
                if solar_wm2 > 0
                else max(0.0, 1.0 - cloud_frac)
            )
            pressure_hpa = _get_series_val(
                (
                    "pressure_msl_ncep_hrrr_conus",
                    "surface_pressure_ncep_hrrr_conus",
                    "pressure_msl",
                    "surface_pressure",
                ),
                idx,
                default=1013.25,
            )
            return {
                "cloud_cover": round(cloud_frac, 3),
                "dewpoint": round(dewpoint, 2),
                "wind_speed": round(wind_kt, 2),
                "wind_u": wind_u,
                "wind_v": wind_v,
                "solar_flux": round(solar_flux, 3),
                "pressure_hpa": round(pressure_hpa, 2),
            }

        hrrr_curr_temp = float(hrrr_temps[curr_idx])
        hrrr_targ_temp = float(hrrr_temps[targ_idx])

        curr_covariates = _extract_covariates(curr_idx, hrrr_curr_temp)
        targ_covariates = _extract_covariates(targ_idx, hrrr_targ_temp)

        baseline = BaselineForecast(
            source="noaa_hrrr_conus",
            issued_at=datetime.now(UTC),
            current_value_forecast=round(hrrr_curr_temp, 2),
            target_value_forecast=round(hrrr_targ_temp, 2),
            forecast_std=1.0,
            covariates=curr_covariates,
            target_covariates=targ_covariates,
        )

        nbm_target_temp: float | None = None
        if isinstance(nbm_temps, list):
            try:
                nbm_idx = cls._nearest_valid_index(times, nbm_temps, target_time)
                val = nbm_temps[nbm_idx]
                if val is not None:
                    nbm_target_temp = round(float(val), 2)
            except ValueError:
                nbm_target_temp = None

        return baseline, nbm_target_temp


class IEMNBMBulletinClient:
    """Async client fetching NOAA NBM station MOS guidance (`tmp` & `tsd`) from IEM (zero-auth)."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = IEM_MOS_URL,
        timeout: float = 10.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def fetch_nbm_entry(
        self,
        station_id: str,
        target_time: datetime,
        default_std: float = 1.6,
    ) -> NBMHourlyEntry | None:
        """Fetch the closest NOAA NBM (NBS) forecast hour containing temperature mean and std."""
        params = {"station": station_id.upper(), "model": "NBS"}
        try:
            if self._external_client is not None:
                resp = await self._external_client.get(self.base_url, params=params)
            else:
                async with httpx.AsyncClient(
                    timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
                ) as client:
                    resp = await client.get(self.base_url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("IEM NBM fetch failed for %s: %s", station_id, exc)
            return None

        return self.parse_iem_mos_payload(
            payload,
            station_id=station_id.upper(),
            target_time=target_time,
            default_std=default_std,
        )

    @classmethod
    def parse_iem_mos_payload(
        cls,
        payload: dict[str, object],
        station_id: str,
        target_time: datetime,
        default_std: float = 1.6,
    ) -> NBMHourlyEntry | None:
        """Select the forecast row closest to `target_time` and return NBMHourlyEntry."""
        rows = payload.get("data")
        if not isinstance(rows, list) or not rows:
            return None

        best_row: dict[str, object] | None = None
        best_diff = float("inf")
        best_dt: datetime | None = None

        for row in rows:
            if not isinstance(row, dict):
                continue
            ftime_raw = row.get("ftime_utc") or row.get("ftime")
            tmp = row.get("tmp")
            if not isinstance(ftime_raw, str) or not isinstance(tmp, (int, float)):
                continue
            dt = _parse_iso_utc(ftime_raw)
            diff = abs((dt - target_time).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_row = row
                best_dt = dt

        if best_row is None or best_dt is None:
            return None

        tsd = best_row.get("tsd")
        std_val = float(tsd) if isinstance(tsd, (int, float)) and float(tsd) > 0 else default_std
        # Clamp floor to 0.75°F because integer-rounded NBM TSD=1 often represents [0.5, 1.5)
        std_val = max(std_val, 0.75)

        return NBMHourlyEntry(
            station_id=station_id,
            valid_hour_utc=best_dt.hour,
            mean_temp_f=float(best_row["tmp"]),  # type: ignore[arg-type]
            std_temp_f=std_val,
        )


class PublicNOAAWeatherFeed(DataFeed):
    """Unified live public weather feed combining METAR/5-min ASOS + NOAA HRRR + NOAA NBM."""

    def __init__(
        self,
        metar_client: AviationWeatherMETARClient | None = None,
        open_meteo_client: OpenMeteoNOAAModelClient | None = None,
        iem_nbm_client: IEMNBMBulletinClient | None = None,
        iem_asos_client: IEMFiveMinuteASOSClient | None = None,
    ) -> None:
        self.metar_client = metar_client or AviationWeatherMETARClient()
        self.open_meteo_client = open_meteo_client or OpenMeteoNOAAModelClient()
        self.iem_nbm_client = iem_nbm_client or IEMNBMBulletinClient()
        if iem_asos_client is not None:
            self.iem_asos_client = iem_asos_client
        elif self.metar_client._external_client is not None:
            self.iem_asos_client = IEMFiveMinuteASOSClient(
                client=self.metar_client._external_client
            )
        else:
            self.iem_asos_client = IEMFiveMinuteASOSClient()

    @staticmethod
    def _merge_station_reading(
        iem_reading: LiveSensorReading | None,
        awc_reading: LiveSensorReading | None,
    ) -> LiveSensorReading | None:
        """Prefer fresher 5-min IEM reading while preserving AWC METAR lag history."""
        if iem_reading is None:
            return awc_reading
        if awc_reading is None:
            return iem_reading

        iem_ts = (
            iem_reading.observed_at.replace(tzinfo=UTC)
            if iem_reading.observed_at.tzinfo is None
            else iem_reading.observed_at.astimezone(UTC)
        )
        awc_ts = (
            awc_reading.observed_at.replace(tzinfo=UTC)
            if awc_reading.observed_at.tzinfo is None
            else awc_reading.observed_at.astimezone(UTC)
        )
        if iem_ts >= awc_ts:
            updates: dict[str, object] = {}
            if not iem_reading.recent_values and awc_reading.recent_values:
                updates["recent_values"] = list(awc_reading.recent_values)
            if (
                iem_reading.covariates.get("pressure_tendency_3h", 0.0) == 0.0
                and awc_reading.covariates.get("pressure_tendency_3h", 0.0) != 0.0
            ):
                covs = dict(iem_reading.covariates)
                covs["pressure_tendency_3h"] = awc_reading.covariates["pressure_tendency_3h"]
                updates["covariates"] = covs
            return iem_reading.model_copy(update=updates) if updates else iem_reading
        return awc_reading

    async def fetch_snapshot_and_benchmark(
        self,
        station_id: str,
        event_id: str,
        target_time: datetime,
        current_time: datetime | None = None,
    ) -> tuple[FeatureSnapshot, GaussianBenchmarkAdapter]:
        """Concurrently fetch live Weather Index basket/METAR, NOAA HRRR, and NOAA NBM."""
        station = resolve_station(station_id)
        now = current_time or datetime.now(UTC)

        async def _fetch_live_reading() -> LiveSensorReading:
            if station.index_member_stations:
                members = station.index_member_stations

                async def _safe_iem() -> dict[str, LiveSensorReading]:
                    try:
                        return await self.iem_asos_client.fetch_basket_readings(members)
                    except Exception as exc:
                        logger.warning(
                            "IEM 5-min basket fetch failed for %s (%s)",
                            station.station_id,
                            exc,
                        )
                        return {}

                async def _safe_awc() -> dict[str, LiveSensorReading]:
                    try:
                        return await self.metar_client.fetch_basket_readings(members, hours=6)
                    except Exception as exc:
                        logger.warning(
                            "AWC METAR basket fetch failed for %s (%s)",
                            station.station_id,
                            exc,
                        )
                        return {}

                iem_readings, awc_readings = await asyncio.gather(_safe_iem(), _safe_awc())
                merged: dict[str, LiveSensorReading] = {}
                for member in members:
                    chosen = self._merge_station_reading(
                        iem_readings.get(member),
                        awc_readings.get(member),
                    )
                    if chosen is not None:
                        merged[member] = chosen

                try:
                    return aggregate_basket_readings(
                        station_id=station.station_id,
                        member_stations=members,
                        readings_by_station=merged,
                    )
                except ValueError as exc:
                    logger.warning(
                        "Weather Index basket quorum not met for %s (%s); "
                        "falling back to primary station reading",
                        station.station_id,
                        exc,
                    )
                    if station.station_id in merged:
                        return merged[station.station_id]

            try:
                return await self.metar_client.fetch_latest(station.station_id, hours=6)
            except Exception as exc:
                logger.warning(
                    "AviationWeather METAR fetch failed for %s (%s); falling back to IEM ASOS",
                    station.station_id,
                    exc,
                )
                return await self.iem_asos_client.fetch_latest(station.station_id)

        live_reading, (hrrr_baseline, om_nbm_temp), iem_entry = await asyncio.gather(
            _fetch_live_reading(),
            self.open_meteo_client.fetch_hrrr_and_nbm(
                station=station,
                current_time=now,
                target_time=target_time,
            ),
            self.iem_nbm_client.fetch_nbm_entry(
                station_id=station.station_id,
                target_time=target_time,
            ),
        )

        # Combine Open-Meteo hourly NBM mean (exact hour resolution) with IEM NBM std (`tsd`)
        if om_nbm_temp is not None:
            nbm_mean = om_nbm_temp
            nbm_std = iem_entry.std_temp_f if iem_entry is not None else 1.5
        elif iem_entry is not None:
            nbm_mean = iem_entry.mean_temp_f
            nbm_std = iem_entry.std_temp_f
        else:
            nbm_mean = hrrr_baseline.target_value_forecast
            nbm_std = 1.6

        snapshot = FeatureSnapshot(
            event_id=event_id,
            station_id=station.station_id,
            target_time=target_time,
            latitude=station.latitude,
            longitude=station.longitude,
            baseline=hrrr_baseline,
            live=live_reading,
        )
        benchmark = GaussianBenchmarkAdapter(
            mean=nbm_mean,
            std=nbm_std,
            continuity_correction=0.5,
            source_name="noaa_nbm_live",
        )
        return snapshot, benchmark

    async def fetch_snapshot(
        self, station_id: str, event_id: str, target_time: datetime
    ) -> FeatureSnapshot:
        snapshot, _ = await self.fetch_snapshot_and_benchmark(
            station_id=station_id,
            event_id=event_id,
            target_time=target_time,
        )
        return snapshot


class IEMFiveMinuteASOSClient:
    """Async client for intra-hour 5-minute ASOS & SPECI observations via IEM current.py."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = IEM_CURRENT_URL,
        timeout: float = 10.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    @staticmethod
    def _iem_station_and_network(station_id: str, network: str | None = None) -> tuple[str, str]:
        code = station_id.strip().upper()
        net = network or IEM_STATION_NETWORKS.get(code, "")
        short = code[1:] if len(code) == 4 and code.startswith("K") else code
        return short, net

    async def fetch_latest(
        self,
        station_id: str,
        network: str | None = None,
        recent_values: list[float] | None = None,
    ) -> LiveSensorReading:
        """Fetch latest 5-minute ASOS / SPECI observation for `station_id`."""
        short_id, resolved_net = self._iem_station_and_network(station_id, network)
        params = {"station": short_id}
        if resolved_net:
            params["network"] = resolved_net
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        return self.parse_iem_current_payload(
            resp.json(),
            station_id=station_id.strip().upper(),
            recent_values=recent_values,
        )

    async def fetch_basket_readings(
        self,
        station_ids: Sequence[str],
    ) -> dict[str, LiveSensorReading]:
        """Fetch latest 5-minute ASOS readings for all `station_ids` in a single HTTP request."""
        members = [s.strip().upper() for s in station_ids if s.strip()]
        if not members:
            return {}
        params = httpx.QueryParams(
            [("station", self._iem_station_and_network(st)[0]) for st in members]
        )
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        return self.parse_iem_basket_payload(resp.json(), station_ids=members)

    async def fetch_basket_latest(
        self,
        station_ids: Sequence[str],
        composite_station_id: str | None = None,
        min_quorum_fraction: float = 0.8,
    ) -> LiveSensorReading:
        """Fetch and aggregate an equal-weighted 5-min ASOS basket composite."""
        members = [s.strip().upper() for s in station_ids if s.strip()]
        if not members:
            raise ValueError("station_ids must be non-empty")
        readings = await self.fetch_basket_readings(members)
        target_id = composite_station_id.strip().upper() if composite_station_id else members[0]
        return aggregate_basket_readings(
            station_id=target_id,
            member_stations=members,
            readings_by_station=readings,
            min_quorum_fraction=min_quorum_fraction,
        )

    @classmethod
    def parse_iem_basket_payload(
        cls,
        payload: object,
        station_ids: Sequence[str],
    ) -> dict[str, LiveSensorReading]:
        """Parse multi-station IEM `current.py` JSON, preferring the freshest reading per station."""
        alias_to_icao: dict[str, str] = {}
        for st in station_ids:
            icao = st.strip().upper()
            short, _ = cls._iem_station_and_network(icao)
            alias_to_icao[icao] = icao
            alias_to_icao[short] = icao

        entries: list[dict[str, object]] = []
        if isinstance(payload, list):
            entries = [item for item in payload if isinstance(item, dict)]
        elif isinstance(payload, dict):
            for key in ("data", "results", "observations", "stations"):
                raw_list = payload.get(key)
                if isinstance(raw_list, list):
                    entries = [item for item in raw_list if isinstance(item, dict)]
                    break
            if not entries and "last_ob" in payload:
                entries = [payload]

        readings: dict[str, LiveSensorReading] = {}
        for item in entries:
            ob = item.get("last_ob")
            ob_dict = ob if isinstance(ob, dict) else item
            raw_id = (
                item.get("station")
                or item.get("id")
                or ob_dict.get("station")
                or ob_dict.get("id")
                or ob_dict.get("icao")
            )
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            canonical = alias_to_icao.get(raw_id.strip().upper())
            if canonical is None:
                continue
            try:
                parsed = cls.parse_iem_current_payload(item, station_id=canonical)
            except ValueError:
                continue
            existing = readings.get(canonical)
            if existing is None or parsed.observed_at > existing.observed_at:
                readings[canonical] = parsed
        return readings

    @classmethod
    def parse_iem_current_payload(
        cls,
        payload: dict[str, object],
        station_id: str,
        recent_values: list[float] | None = None,
    ) -> LiveSensorReading:
        """Parse IEM `current.py` JSON into a LiveSensorReading, preferring raw METAR/SPECI."""
        last_ob = payload.get("last_ob")
        ob = last_ob if isinstance(last_ob, dict) else payload

        utc_valid = ob.get("utc_valid") or ob.get("valid")
        observed_at = (
            _parse_iso_utc(str(utc_valid)) if isinstance(utc_valid, str) else datetime.now(UTC)
        )

        raw_str = ob.get("raw") or ob.get("metar")
        if isinstance(raw_str, str) and raw_str.strip():
            try:
                return METARParser.parse_reading(
                    raw_str,
                    station_id=station_id,
                    observed_at=observed_at,
                    recent_values=recent_values,
                )
            except ValueError:
                pass

        tmpf = ob.get("airtemp[F]") or ob.get("tmpf")
        if not isinstance(tmpf, (int, float)):
            raise ValueError(f"IEM current payload missing temperature for {station_id}: {ob}")
        dwpf = ob.get("dewpointtemp[F]") or ob.get("dwpf")
        sknt = ob.get("windspeed[kt]") or ob.get("sknt") or 0.0
        drct = ob.get("winddirection[deg]") or ob.get("drct")
        wind_kt = float(sknt) if isinstance(sknt, (int, float)) else 0.0
        wind_dir = float(drct) if isinstance(drct, (int, float)) else None
        wind_u, wind_v = wind_speed_dir_to_uv(wind_kt, wind_dir)
        pres = ob.get("mslp[mb]") or ob.get("pres[mb]")
        pressure_hpa = float(pres) if isinstance(pres, (int, float)) else 1013.25

        return LiveSensorReading(
            station_id=station_id,
            observed_at=observed_at,
            actual_value=round(float(tmpf), 2),
            recent_values=list(recent_values or []),
            covariates={
                "cloud_cover": 0.0,
                "dewpoint": (
                    round(float(dwpf), 2)
                    if isinstance(dwpf, (int, float))
                    else round(float(tmpf) - 10.0, 2)
                ),
                "wind_speed": round(wind_kt, 2),
                "wind_u": wind_u,
                "wind_v": wind_v,
                "solar_flux": 1.0,
                "pressure_hpa": round(pressure_hpa, 2),
                "pressure_tendency_3h": 0.0,
            },
        )

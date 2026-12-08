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
import csv
import io
import json
import logging
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.data.features import BaselineForecast, FeatureSnapshot, LiveSensorReading
from src.data.feeds import DataFeed, METARParser, celsius_to_fahrenheit
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMHourlyEntry

logger = logging.getLogger(__name__)

AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
NWS_OBS_URL = "https://api.weather.gov/stations/{station_id}/observations/latest"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
IEM_MOS_URL = "https://mesonet.agron.iastate.edu/api/1/mos.json"

DEFAULT_HTTP_HEADERS = {"User-Agent": "pred-market-analyzer/0.1 (probabilistic-research)"}


class WeatherStation(BaseModel):
    """Metadata mapping an ICAO weather station to its coordinates and Kalshi hourly series."""

    model_config = ConfigDict(frozen=True)

    station_id: str = Field(..., min_length=3, max_length=5)
    name: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    kalshi_hourly_series: str


DEFAULT_STATIONS: dict[str, WeatherStation] = {
    "KLAX": WeatherStation(
        station_id="KLAX",
        name="Coastal Los Angeles (LAX)",
        latitude=33.9425,
        longitude=-118.4081,
        kalshi_hourly_series="KXTEMPLAXHS",
    ),
    "KNYC": WeatherStation(
        station_id="KNYC",
        name="New York City (Central Park)",
        latitude=40.7789,
        longitude=-73.9692,
        kalshi_hourly_series="KXTEMPNYCHS",
    ),
    "KORD": WeatherStation(
        station_id="KORD",
        name="Chicago Metro Area (O'Hare)",
        latitude=41.9742,
        longitude=-87.9073,
        kalshi_hourly_series="KXTEMPCHIHS",
    ),
    "KMIA": WeatherStation(
        station_id="KMIA",
        name="Miami International (MIA)",
        latitude=25.7959,
        longitude=-80.2870,
        kalshi_hourly_series="KXTEMPMIAH",
    ),
    "KAUS": WeatherStation(
        station_id="KAUS",
        name="Austin-Bergstrom (AUS)",
        latitude=30.1975,
        longitude=-97.6664,
        kalshi_hourly_series="KXTEMPAUSH",
    ),
    "KDCA": WeatherStation(
        station_id="KDCA",
        name="Washington Reagan (DCA)",
        latitude=38.8512,
        longitude=-77.0402,
        kalshi_hourly_series="KXTEMPDCH",
    ),
    "KBOS": WeatherStation(
        station_id="KBOS",
        name="Boston Logan (BOS)",
        latitude=42.3656,
        longitude=-71.0096,
        kalshi_hourly_series="KXTEMPBOSH",
    ),
}

SERIES_TO_STATION: dict[str, WeatherStation] = {
    st.kalshi_hourly_series: st for st in DEFAULT_STATIONS.values()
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


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: object = None,
    max_attempts: int = 4,
) -> httpx.Response:
    """GET with bounded backoff on transient 429/502/503 responses."""
    for attempt in range(max_attempts):
        resp = await client.get(url, params=params)  # type: ignore[arg-type]
        if resp.status_code in {429, 502, 503} and attempt + 1 < max_attempts:
            await asyncio.sleep(1.5 * (2**attempt))
            continue
        return resp
    return resp


def _cloud_fraction_from_awc(clouds: list[dict[str, object]] | None) -> float:
    cover_map = {"CLR": 0.0, "SKC": 0.0, "FEW": 0.25, "SCT": 0.50, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}
    if not clouds:
        return 0.0
    return max(
        (cover_map.get(str(layer.get("cover", "")).upper(), 0.0) for layer in clouds),
        default=0.0,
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

    async def _fetch_nws_latest(
        self, client: httpx.AsyncClient, station_id: str
    ) -> tuple[datetime, float, float | None, float | None, float | None] | None:
        """Fetch sub-hourly NWS observation (temp_f, dewpoint_f, wind_kt, cloud_frac)."""
        url = NWS_OBS_URL.format(station_id=station_id.upper())
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            props = resp.json().get("properties", {})
            ts_raw = props.get("timestamp")
            temp_c = (props.get("temperature") or {}).get("value")
            if not isinstance(ts_raw, str) or not isinstance(temp_c, (int, float)):
                return None
            obs_dt = _parse_iso_utc(ts_raw)
            dewp_c = (props.get("dewpoint") or {}).get("value")
            wind_kmh = (props.get("windSpeed") or {}).get("value")
            layers = props.get("cloudLayers") or []
            cover_map = {"CLR": 0.0, "SKC": 0.0, "FEW": 0.25, "SCT": 0.50, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}
            cloud_frac: float | None = None
            if isinstance(layers, list) and layers:
                cloud_frac = max(
                    (
                        cover_map.get(str(layer.get("amount", "")).upper(), 0.0)
                        for layer in layers
                        if isinstance(layer, dict)
                    ),
                    default=0.0,
                )
            return (
                obs_dt,
                round(celsius_to_fahrenheit(float(temp_c)), 2),
                round(celsius_to_fahrenheit(float(dewp_c)), 2) if isinstance(dewp_c, (int, float)) else None,
                round(float(wind_kmh) * 0.539957, 2) if isinstance(wind_kmh, (int, float)) else None,
                cloud_frac,
            )
        except Exception:
            return None

    async def fetch_latest(self, station_id: str, hours: int = 6) -> LiveSensorReading:
        """Fetch latest METAR reading plus recent chronological temperatures for lag features."""
        params = {"ids": station_id.upper(), "hours": str(hours), "format": "json"}
        nws_latest: tuple[datetime, float, float | None, float | None, float | None] | None = None
        if self._external_client is not None:
            resp = await _get_with_retry(self._external_client, self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp, nws_latest = await asyncio.gather(
                    _get_with_retry(client, self.base_url, params=params),
                    self._fetch_nws_latest(client, station_id),
                )
        resp.raise_for_status()
        records = resp.json()
        if not isinstance(records, list) or not records:
            raise ValueError(f"No METAR records returned by AviationWeather for {station_id}")

        reading = self.parse_awc_records(records, station_id=station_id.upper())
        if nws_latest is not None and nws_latest[0] > reading.observed_at:
            obs_dt, temp_f, dewp_f, wind_kt, cloud_frac = nws_latest
            covs = dict(reading.covariates)
            if dewp_f is not None:
                covs["dewpoint"] = dewp_f
            if wind_kt is not None:
                covs["wind_speed"] = wind_kt
            if cloud_frac is not None:
                covs["cloud_cover"] = cloud_frac
                covs["solar_flux"] = max(0.0, 1.0 - cloud_frac)
            reading = reading.model_copy(
                update={
                    "observed_at": obs_dt,
                    "actual_value": temp_f,
                    "recent_values": [*reading.recent_values[-3:], reading.actual_value],
                    "covariates": covs,
                }
            )
        return reading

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

        # Prefer high-precision METAR rawOb T-group when available
        raw_ob = latest.get("rawOb")
        if isinstance(raw_ob, str) and raw_ob.strip():
            try:
                return METARParser.parse_reading(
                    raw_ob,
                    station_id=station_id,
                    observed_at=observed_at,
                    recent_values=recent_temps_f[-4:],
                )
            except ValueError:
                pass

        temp_c = latest.get("temp")
        if not isinstance(temp_c, (int, float)):
            raise ValueError(f"METAR record missing numeric temp for {station_id}: {latest}")
        dewp_c = latest.get("dewp")
        wspd = latest.get("wspd")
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
                "wind_speed": float(wspd) if isinstance(wspd, (int, float)) else 0.0,
                "solar_flux": max(0.0, 1.0 - cloud_frac),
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
            "hourly": "temperature_2m,cloud_cover,dew_point_2m,wind_speed_10m,shortwave_radiation",
            "models": "ncep_hrrr_conus,ncep_nbm_conus",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "kn",
            "timezone": "GMT",
            "forecast_days": "2",
        }
        if self._external_client is not None:
            resp = await _get_with_retry(self._external_client, self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await _get_with_retry(client, self.base_url, params=params)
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

        def _get_series_val(key: str, idx: int, default: float = 0.0, scale: float = 1.0) -> float:
            series = hourly.get(key)
            if isinstance(series, list) and idx < len(series) and series[idx] is not None:
                return float(series[idx]) * scale
            return default

        hrrr_curr_temp = float(hrrr_temps[curr_idx])
        hrrr_targ_temp = float(hrrr_temps[targ_idx])

        cloud_frac = _get_series_val("cloud_cover_ncep_hrrr_conus", curr_idx, 0.0, scale=0.01)
        dewpoint = _get_series_val(
            "dew_point_2m_ncep_hrrr_conus", curr_idx, default=hrrr_curr_temp - 10.0
        )
        wind_kt = _get_series_val("wind_speed_10m_ncep_hrrr_conus", curr_idx, 0.0)
        has_sw = isinstance(hourly.get("shortwave_radiation_ncep_hrrr_conus"), list)
        solar_wm2 = _get_series_val("shortwave_radiation_ncep_hrrr_conus", curr_idx, 0.0)
        solar_flux = (
            min(1.0, max(0.0, solar_wm2 / 900.0))
            if has_sw
            else max(0.0, 1.0 - cloud_frac)
        )

        baseline = BaselineForecast(
            source="noaa_hrrr_conus",
            issued_at=datetime.now(UTC),
            current_value_forecast=round(hrrr_curr_temp, 2),
            target_value_forecast=round(hrrr_targ_temp, 2),
            forecast_std=1.0,
            covariates={
                "cloud_cover": round(cloud_frac, 3),
                "dewpoint": round(dewpoint, 2),
                "wind_speed": round(wind_kt, 2),
                "solar_flux": round(solar_flux, 3),
            },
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
    """Unified live public weather feed combining METAR + NOAA HRRR + NOAA NBM."""

    def __init__(
        self,
        metar_client: AviationWeatherMETARClient | None = None,
        open_meteo_client: OpenMeteoNOAAModelClient | None = None,
        iem_nbm_client: IEMNBMBulletinClient | None = None,
    ) -> None:
        self.metar_client = metar_client or AviationWeatherMETARClient()
        self.open_meteo_client = open_meteo_client or OpenMeteoNOAAModelClient()
        self.iem_nbm_client = iem_nbm_client or IEMNBMBulletinClient()

    async def fetch_snapshot_and_benchmark(
        self,
        station_id: str,
        event_id: str,
        target_time: datetime,
        current_time: datetime | None = None,
    ) -> tuple[FeatureSnapshot, GaussianBenchmarkAdapter]:
        """Concurrently fetch live METAR, NOAA HRRR baseline, and NOAA NBM Gaussian benchmark."""
        station = resolve_station(station_id)
        now = current_time or datetime.now(UTC)

        live_reading, (hrrr_baseline, om_nbm_temp), iem_entry = await asyncio.gather(
            self.metar_client.fetch_latest(station.station_id, hours=6),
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

        if hrrr_baseline.covariates.get("solar_flux", 0.0) <= 0.005:
            live_covs = dict(live_reading.covariates)
            live_covs["solar_flux"] = 0.0
            live_reading = live_reading.model_copy(update={"covariates": live_covs})

        snapshot = FeatureSnapshot(
            event_id=event_id,
            station_id=station.station_id,
            target_time=target_time,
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


IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_ASOS_SKY_MAP: dict[str, float] = {
    "CLR": 0.0,
    "SKC": 0.0,
    "FEW": 0.25,
    "SCT": 0.50,
    "BKN": 0.75,
    "OVC": 1.0,
    "VV": 1.0,
}


def _parse_asos_float(val: str | None) -> float | None:
    if val is None:
        return None
    cleaned = val.strip()
    if not cleaned or cleaned in {"M", "T", "null", "None"}:
        return None
    try:
        parsed = float(cleaned)
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


async def fetch_historical_training_samples(
    station_id: str,
    days: int = 60,
    cache_ttl_seconds: float = 6.0 * 3600.0,
) -> tuple[list[FeatureSnapshot], list[float], list[float]]:
    """Fetch aligned historical IEM ASOS METAR + Open-Meteo HRRR/NBM samples for live training.

    Caches the aligned dataset under `~/.cache/pred_market_analyzer/` for `cache_ttl_seconds`
    (default 6 hours) to avoid repeated 60-day Open-Meteo calls.
    """
    station = resolve_station(station_id)
    cache_dir = Path.home() / ".cache" / "pred_market_analyzer"
    cache_file = cache_dir / f"hist_v2_{station.station_id}_{days}d.json"
    if cache_ttl_seconds > 0 and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < cache_ttl_seconds:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                snaps = [FeatureSnapshot.model_validate(s) for s in cached["snapshots"]]
                deltas = [float(x) for x in cached["realized_deltas"]]
                nbms = [float(x) for x in cached["nbm_means"]]
                if snaps:
                    return snaps, deltas, nbms
            except Exception:
                pass

    asos_id = station.station_id[1:] if len(station.station_id) == 4 and station.station_id.startswith("K") else station.station_id
    end_dt = datetime.now(UTC)
    start_dt = end_dt - timedelta(days=days + 1)

    asos_params: tuple[tuple[str, str], ...] = (
        ("station", asos_id),
        ("data", "tmpf"),
        ("data", "dwpf"),
        ("data", "sknt"),
        ("data", "skyc1"),
        ("year1", str(start_dt.year)),
        ("month1", str(start_dt.month)),
        ("day1", str(start_dt.day)),
        ("year2", str(end_dt.year)),
        ("month2", str(end_dt.month)),
        ("day2", str(end_dt.day)),
        ("tz", "UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("elev", "no"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
        ("report_type", "3"),
    )
    om_params = {
        "latitude": f"{station.latitude:.4f}",
        "longitude": f"{station.longitude:.4f}",
        "hourly": "temperature_2m,cloud_cover,dew_point_2m,wind_speed_10m,shortwave_radiation",
        "models": "ncep_hrrr_conus,ncep_nbm_conus",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "kn",
        "timezone": "GMT",
        "past_days": str(days),
        "forecast_days": "1",
    }

    async with httpx.AsyncClient(timeout=30.0, headers=DEFAULT_HTTP_HEADERS) as client:
        asos_resp, om_resp = await asyncio.gather(
            _get_with_retry(client, IEM_ASOS_URL, params=asos_params),
            _get_with_retry(client, OPEN_METEO_URL, params=om_params),
        )
    asos_resp.raise_for_status()
    om_resp.raise_for_status()

    obs_by_hr: dict[datetime, tuple[float, dict[str, float]]] = {}
    for row in csv.DictReader(io.StringIO(asos_resp.text)):
        valid_raw = row.get("valid")
        tmpf = _parse_asos_float(row.get("tmpf"))
        if not valid_raw or tmpf is None:
            continue
        dt = datetime.strptime(valid_raw.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        bucket_hr = (dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        dist_sec = abs((bucket_hr - dt).total_seconds())
        dwpf = _parse_asos_float(row.get("dwpf"))
        sknt = _parse_asos_float(row.get("sknt"))
        sky = (row.get("skyc1") or "").strip().upper()
        payload = {
            "tmpf": tmpf,
            "dwpf": dwpf if dwpf is not None else tmpf - 10.0,
            "sknt": sknt if sknt is not None else 0.0,
            "cloud_cover": _ASOS_SKY_MAP.get(sky, 0.0),
        }
        prev = obs_by_hr.get(bucket_hr)
        if prev is None or dist_sec < prev[0]:
            obs_by_hr[bucket_hr] = (dist_sec, payload)

    hourly = om_resp.json().get("hourly", {})
    raw_times = hourly.get("time", [])
    hrrr_t = hourly.get("temperature_2m_ncep_hrrr_conus", [])
    nbm_t = hourly.get("temperature_2m_ncep_nbm_conus", [])
    hrrr_cc = hourly.get("cloud_cover_ncep_hrrr_conus", [])
    hrrr_dp = hourly.get("dew_point_2m_ncep_hrrr_conus", [])
    hrrr_ws = hourly.get("wind_speed_10m_ncep_hrrr_conus", [])
    hrrr_sw = hourly.get("shortwave_radiation_ncep_hrrr_conus", [])

    om_by_hr: dict[datetime, dict[str, float]] = {}
    for idx, t_raw in enumerate(raw_times):
        t_val = hrrr_t[idx] if idx < len(hrrr_t) else None
        nbm_val = nbm_t[idx] if idx < len(nbm_t) else None
        if t_val is None or nbm_val is None:
            continue
        dt = _parse_iso_utc(str(t_raw))
        cc_raw = hrrr_cc[idx] if idx < len(hrrr_cc) and hrrr_cc[idx] is not None else 0.0
        dp_raw = hrrr_dp[idx] if idx < len(hrrr_dp) and hrrr_dp[idx] is not None else float(t_val) - 10.0
        ws_raw = hrrr_ws[idx] if idx < len(hrrr_ws) and hrrr_ws[idx] is not None else 0.0
        sw_raw = hrrr_sw[idx] if idx < len(hrrr_sw) and hrrr_sw[idx] is not None else 0.0
        cc_frac = float(cc_raw) * 0.01
        solar = min(1.0, max(0.0, float(sw_raw) / 900.0))
        om_by_hr[dt] = {
            "hrrr_temp": float(t_val),
            "nbm_temp": float(nbm_val),
            "cloud_cover": cc_frac,
            "dewpoint": float(dp_raw),
            "wind_speed": float(ws_raw),
            "solar_flux": solar,
        }

    snapshots: list[FeatureSnapshot] = []
    realized_deltas: list[float] = []
    nbm_means: list[float] = []
    obs_clean = {hr: data for hr, (_, data) in obs_by_hr.items()}

    for target_hr in sorted(set(obs_clean.keys()) & set(om_by_hr.keys())):
        open_hr = target_hr - timedelta(hours=1)
        if open_hr not in obs_clean or open_hr not in om_by_hr:
            continue
        live_obs = obs_clean[open_hr]
        target_obs = obs_clean[target_hr]
        hrrr_open = om_by_hr[open_hr]
        hrrr_targ = om_by_hr[target_hr]
        recent = [
            obs_clean[open_hr - timedelta(hours=lag)]["tmpf"]
            for lag in (3, 2, 1)
            if (open_hr - timedelta(hours=lag)) in obs_clean
        ]
        is_day = hrrr_open["solar_flux"] > 0.005 or hrrr_targ["solar_flux"] > 0.005
        snapshots.append(
            FeatureSnapshot(
                event_id=f"HIST-{station.station_id}-{target_hr.strftime('%Y%m%d%H')}",
                station_id=station.station_id,
                target_time=target_hr,
                baseline=BaselineForecast(
                    source="noaa_hrrr_conus",
                    issued_at=open_hr,
                    current_value_forecast=hrrr_open["hrrr_temp"],
                    target_value_forecast=hrrr_targ["hrrr_temp"],
                    forecast_std=1.0,
                    covariates={
                        "cloud_cover": hrrr_open["cloud_cover"],
                        "dewpoint": hrrr_open["dewpoint"],
                        "wind_speed": hrrr_open["wind_speed"],
                        "solar_flux": hrrr_open["solar_flux"],
                    },
                ),
                live=LiveSensorReading(
                    station_id=station.station_id,
                    observed_at=open_hr,
                    actual_value=live_obs["tmpf"],
                    recent_values=recent,
                    covariates={
                        "cloud_cover": live_obs["cloud_cover"],
                        "dewpoint": live_obs["dwpf"],
                        "wind_speed": live_obs["sknt"],
                        "solar_flux": max(0.0, 1.0 - live_obs["cloud_cover"]) if is_day else 0.0,
                    },
                ),
            )
        )
        realized_deltas.append(target_obs["tmpf"] - live_obs["tmpf"])
        nbm_means.append(hrrr_targ["nbm_temp"])

    if cache_ttl_seconds > 0 and snapshots:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "snapshots": [s.model_dump(mode="json") for s in snapshots],
                "realized_deltas": realized_deltas,
                "nbm_means": nbm_means,
            }
            cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")
        except Exception:
            pass

    return snapshots, realized_deltas, nbm_means

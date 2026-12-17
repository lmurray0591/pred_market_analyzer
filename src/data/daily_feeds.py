"""Public daily weather data loaders: IEM NWS CLI settlement archive & multi-model daily NWP.

Provides:
1. `IEMNWSCLIClient`: fetches official NWS Daily Climate Report (CLI) settled highs & lows
   from IEM (`mesonet.agron.iastate.edu/json/cli.py`) — the exact Kalshi daily settlement source.
2. `OpenMeteoMultiModelDailyClient`: fetches daily max/min forecasts across HRRR, NBM, ECMWF,
   and GFS (`api.open-meteo.com/v1/forecast`) and constructs `DailyFeatureSnapshot`s.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.data.live_feeds import (
    DEFAULT_HTTP_HEADERS,
    OPEN_METEO_URL,
    WeatherStation,
    resolve_station,
)
from src.models.daily import DailyFeatureSnapshot, DailyTargetType, NWSCLIBiasAdjuster

IEM_CLI_URL = "https://mesonet.agron.iastate.edu/json/cli.py"


class DailyCLIRecord(BaseModel):
    """Official NWS Daily Climate Report (CLI) settled daily high & low temperatures."""

    model_config = ConfigDict(frozen=True)

    station_id: str = Field(..., min_length=3, max_length=5)
    trade_date: date
    high_f: float | None = None
    low_f: float | None = None


class MultiModelDailyForecast(BaseModel):
    """Aligned daily max/min point forecasts across HRRR, NBM, ECMWF, and GFS."""

    model_config = ConfigDict(frozen=True)

    station_id: str
    trade_date: date
    target_type: DailyTargetType
    hrrr_f: float | None = None
    nbm_f: float | None = None
    ecmwf_f: float | None = None
    gfs_f: float | None = None

    @property
    def available_forecasts(self) -> list[float]:
        return [
            v
            for v in (self.hrrr_f, self.nbm_f, self.ecmwf_f, self.gfs_f)
            if v is not None
        ]

    @property
    def consensus_mean_f(self) -> float:
        vals = self.available_forecasts
        if not vals:
            raise ValueError("No valid daily model forecasts available")
        return float(np.mean(vals))

    @property
    def model_spread_std_f(self) -> float:
        vals = self.available_forecasts
        return float(np.std(vals)) if len(vals) >= 2 else 0.0


class IEMNWSCLIClient:
    """Async client fetching official NWS CLI daily settlement reports from IEM (zero-auth)."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = IEM_CLI_URL,
        timeout: float = 15.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def fetch_year(self, station_id: str, year: int) -> list[DailyCLIRecord]:
        """Fetch all NWS CLI daily high/low records for `station_id` in `year`."""
        params = {"station": station_id.strip().upper(), "year": str(year)}
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        return self.parse_iem_cli_payload(resp.json(), station_id=station_id.strip().upper())

    @classmethod
    def parse_iem_cli_payload(
        cls,
        payload: dict[str, object],
        station_id: str,
    ) -> list[DailyCLIRecord]:
        """Parse IEM `cli.py` JSON into chronological DailyCLIRecords."""
        results = payload.get("results")
        if not isinstance(results, list):
            return []

        records: list[DailyCLIRecord] = []
        for row in results:
            if not isinstance(row, dict):
                continue
            valid_raw = row.get("valid")
            if not isinstance(valid_raw, str):
                continue
            try:
                td = date.fromisoformat(valid_raw[:10])
            except ValueError:
                continue

            high_raw = row.get("high")
            low_raw = row.get("low")
            high_f = float(high_raw) if isinstance(high_raw, (int, float)) else None
            low_f = float(low_raw) if isinstance(low_raw, (int, float)) else None
            if high_f is None and low_f is None:
                continue

            records.append(
                DailyCLIRecord(
                    station_id=station_id,
                    trade_date=td,
                    high_f=high_f,
                    low_f=low_f,
                )
            )
        records.sort(key=lambda r: r.trade_date)
        return records


class OpenMeteoMultiModelDailyClient:
    """Async client fetching daily max/min forecasts across HRRR, NBM, ECMWF, and GFS."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPEN_METEO_URL,
        timeout: float = 15.0,
    ) -> None:
        self._external_client = client
        self.base_url = base_url
        self.timeout = timeout

    async def fetch_daily_forecasts(
        self,
        station_or_series: str,
        target_date: date,
        target_type: DailyTargetType = DailyTargetType.DAILY_HIGH,
    ) -> MultiModelDailyForecast:
        """Fetch multi-model daily max/min forecasts for `station_or_series` on `target_date`."""
        station = resolve_station(station_or_series)
        params = {
            "latitude": f"{station.latitude:.4f}",
            "longitude": f"{station.longitude:.4f}",
            "daily": "temperature_2m_max,temperature_2m_min",
            "models": "ncep_hrrr_conus,ncep_nbm_conus,ecmwf_ifs025,gfs_seamless",
            "temperature_unit": "fahrenheit",
            "timezone": "auto",
            "forecast_days": "3",
        }
        if self._external_client is not None:
            resp = await self._external_client.get(self.base_url, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=DEFAULT_HTTP_HEADERS
            ) as client:
                resp = await client.get(self.base_url, params=params)
        resp.raise_for_status()
        return self.parse_multi_model_daily_payload(
            resp.json(),
            station=station,
            target_date=target_date,
            target_type=target_type,
        )

    @classmethod
    def parse_multi_model_daily_payload(
        cls,
        payload: dict[str, object],
        station: WeatherStation,
        target_date: date,
        target_type: DailyTargetType = DailyTargetType.DAILY_HIGH,
    ) -> MultiModelDailyForecast:
        """Extract HRRR, NBM, ECMWF, and GFS daily max/min values for `target_date`."""
        daily = payload.get("daily")
        if not isinstance(daily, dict):
            raise ValueError("Open-Meteo daily payload missing 'daily' object")
        raw_dates = daily.get("time")
        if not isinstance(raw_dates, list) or not raw_dates:
            raise ValueError("Open-Meteo daily payload missing 'time' list")

        target_iso = target_date.isoformat()
        idx = -1
        for i, d_str in enumerate(raw_dates):
            if str(d_str)[:10] == target_iso:
                idx = i
                break
        if idx < 0:
            raise ValueError(f"Target date {target_iso} not found in Open-Meteo daily dates")

        prefix = (
            "temperature_2m_max"
            if target_type == DailyTargetType.DAILY_HIGH
            else "temperature_2m_min"
        )

        def _get(model_suffix: str) -> float | None:
            arr = daily.get(f"{prefix}_{model_suffix}")
            if isinstance(arr, list) and idx < len(arr) and arr[idx] is not None:
                return round(float(arr[idx]), 2)
            return None

        return MultiModelDailyForecast(
            station_id=station.station_id,
            trade_date=target_date,
            target_type=target_type,
            hrrr_f=_get("ncep_hrrr_conus"),
            nbm_f=_get("ncep_nbm_conus"),
            ecmwf_f=_get("ecmwf_ifs025"),
            gfs_f=_get("gfs_seamless"),
        )

    @staticmethod
    def to_daily_snapshot(
        event_id: str,
        station: WeatherStation,
        forecast: MultiModelDailyForecast,
        current_temp: float,
        observed_extreme_so_far: float | None = None,
        hours_remaining_in_day: float = 12.0,
        nbm_daily_std: float = 2.2,
        cli_bias_adjuster: NWSCLIBiasAdjuster | None = None,
        as_of: datetime | None = None,
        covariates: dict[str, float] | None = None,
    ) -> DailyFeatureSnapshot:
        """Assemble a DailyFeatureSnapshot from multi-model NWP + live intraday extreme."""
        adjuster = cli_bias_adjuster or NWSCLIBiasAdjuster()
        bias_mag = abs(adjuster.signed_bias(forecast.target_type))
        return DailyFeatureSnapshot(
            event_id=event_id,
            station_id=station.station_id,
            trade_date=forecast.trade_date,
            as_of=as_of or datetime.now(UTC),
            target_type=forecast.target_type,
            latitude=station.latitude,
            longitude=station.longitude,
            baseline_daily_forecast=round(forecast.consensus_mean_f, 2),
            hrrr_daily_forecast=forecast.hrrr_f,
            nbm_daily_forecast=forecast.nbm_f,
            nbm_daily_std=max(nbm_daily_std, forecast.model_spread_std_f),
            ecmwf_daily_forecast=forecast.ecmwf_f,
            gfs_daily_forecast=forecast.gfs_f,
            current_temp=current_temp,
            observed_extreme_so_far=observed_extreme_so_far,
            hours_remaining_in_day=hours_remaining_in_day,
            cli_peak_bias_f=bias_mag,
            covariates=dict(covariates or {}),
        )


class HistoricalDailyDataset(BaseModel):
    """Aligned historical daily snapshots and realized NWS CLI highs for training."""

    model_config = ConfigDict(frozen=True)

    station_id: str
    start_date: date
    end_date: date
    snapshots: list[DailyFeatureSnapshot]
    realized_cli_highs: list[float]
    empirical_cli_bias_f: float
    empirical_residual_std_f: float


async def fetch_historical_daily_dataset(
    station_or_series: str,
    start_date: date,
    end_date: date,
    cli_client: IEMNWSCLIClient | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> HistoricalDailyDataset:
    """Fetch NWS CLI daily highs + Open-Meteo archive daily highs for training."""
    station = resolve_station(station_or_series)
    if station.daily_cli_station_id:
        station = resolve_station(station.daily_cli_station_id)

    nws_cli = cli_client or IEMNWSCLIClient()
    cli_by_date: dict[date, float] = {}
    for yr in range(start_date.year, end_date.year + 1):
        recs = await nws_cli.fetch_year(station.station_id, yr)
        for rec in recs:
            if rec.high_f is not None and start_date <= rec.trade_date <= end_date:
                cli_by_date[rec.trade_date] = rec.high_f

    archive_url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": f"{station.latitude:.4f}",
        "longitude": f"{station.longitude:.4f}",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min",
        "temperature_unit": "fahrenheit",
        "timezone": "auto",
    }
    if http_client is not None:
        resp = await http_client.get(archive_url, params=params)
    else:
        async with httpx.AsyncClient(timeout=30.0, headers=DEFAULT_HTTP_HEADERS) as client:
            resp = await client.get(archive_url, params=params)
    resp.raise_for_status()
    payload = resp.json()
    daily = payload.get("daily") if isinstance(payload, dict) else None
    if not isinstance(daily, dict):
        raise ValueError("Open-Meteo archive payload missing 'daily' object")

    dates_raw = daily.get("time") or []
    tmax_raw = daily.get("temperature_2m_max") or []
    tmin_raw = daily.get("temperature_2m_min") or []

    snapshots: list[DailyFeatureSnapshot] = []
    realized: list[float] = []
    diffs: list[float] = []

    for i, d_str in enumerate(dates_raw):
        if i >= len(tmax_raw) or tmax_raw[i] is None:
            continue
        td = date.fromisoformat(str(d_str)[:10])
        cli_high = cli_by_date.get(td)
        if cli_high is None:
            continue
        tmax_f = float(tmax_raw[i])
        tmin_f = (
            float(tmin_raw[i]) if i < len(tmin_raw) and tmin_raw[i] is not None else tmax_f - 10.0
        )
        diffs.append(cli_high - tmax_f)
        snapshots.append(
            DailyFeatureSnapshot(
                event_id=f"{station.kalshi_daily_high_series or station.station_id}-{td.isoformat()}",
                station_id=station.station_id,
                trade_date=td,
                as_of=datetime(td.year, td.month, td.day, 12, 0, tzinfo=UTC),
                target_type=DailyTargetType.DAILY_HIGH,
                latitude=station.latitude,
                longitude=station.longitude,
                baseline_daily_forecast=tmax_f,
                hrrr_daily_forecast=tmax_f,
                nbm_daily_forecast=tmax_f,
                nbm_daily_std=2.2,
                ecmwf_daily_forecast=tmax_f,
                gfs_daily_forecast=tmax_f,
                current_temp=tmin_f,
                observed_extreme_so_far=tmin_f,
                hours_remaining_in_day=12.0,
                cli_peak_bias_f=0.7,
            )
        )
        realized.append(cli_high)

    if len(snapshots) < 30:
        raise RuntimeError(
            f"Insufficient aligned daily records for {station.station_id}: {len(snapshots)} < 30"
        )

    emp_bias = float(np.mean(diffs))
    emp_std = max(0.8, float(np.std(np.array(diffs) - emp_bias)))
    return HistoricalDailyDataset(
        station_id=station.station_id,
        start_date=start_date,
        end_date=end_date,
        snapshots=snapshots,
        realized_cli_highs=realized,
        empirical_cli_bias_f=round(emp_bias, 3),
        empirical_residual_std_f=round(emp_std, 3),
    )

"""Daily High/Low temperature weather feeds, station registry, and bucket-probability forecaster.

Supports Kalshi NWS CLI daily high (`KXHIGH*`) and daily low (`KXLOW*`) markets:
- Single NWS CLI station per series (e.g., Central Park KNYC for NY, Midway KMDW for Chicago).
- Exact Local Standard Time (LST) midnight-to-midnight day boundaries used by NWS CLI reports.
- Observed-so-far max/min from AviationWeather METAR (including 6-hour maxT/minT groups).
- Remaining-hours multi-model hourly forecast from Open-Meteo (with disk caching & 429 fallback).
- Exact lock-in + 0.5°F continuity-corrected bucket probabilities (`less`, `between`, `greater`).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx

from src.schemas import ForecastDistribution, MarketRung

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(".cache/weather_history")
_OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
_EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(?:$|-)")
_MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


@dataclass(frozen=True)
class DailyWeatherStation:
    """Single NWS CLI station metadata for a Kalshi daily high or low temperature series."""

    series_ticker: str
    station_id: str
    city_name: str
    lat: float
    lon: float
    std_utc_offset_hours: int
    metric: Literal["high", "low"] = "high"


# Active US Kalshi Daily High & Low temperature series mapped to their exact NWS CLI station.
# NWS CLI days always run midnight-to-midnight Local Standard Time (LST), year-round.
DAILY_STATIONS: dict[str, DailyWeatherStation] = {
    # Daily High series
    "KXHIGHNY": DailyWeatherStation(
        "KXHIGHNY", "KNYC", "New York City (Central Park)", 40.7789, -73.9692, -5, "high"
    ),
    "KXHIGHCHI": DailyWeatherStation(
        "KXHIGHCHI", "KMDW", "Chicago (Midway)", 41.7868, -87.7522, -6, "high"
    ),
    "KXHIGHLAX": DailyWeatherStation(
        "KXHIGHLAX", "KLAX", "Los Angeles (LAX)", 33.9425, -118.4081, -8, "high"
    ),
    "KXHIGHMIA": DailyWeatherStation(
        "KXHIGHMIA", "KMIA", "Miami (MIA)", 25.7959, -80.2870, -5, "high"
    ),
    "KXHIGHAUS": DailyWeatherStation(
        "KXHIGHAUS", "KAUS", "Austin (AUS)", 30.1945, -97.6699, -6, "high"
    ),
    "KXHIGHDEN": DailyWeatherStation(
        "KXHIGHDEN", "KDEN", "Denver (DEN)", 39.8561, -104.6737, -7, "high"
    ),
    "KXHIGHTDAL": DailyWeatherStation(
        "KXHIGHTDAL", "KDFW", "Dallas (DFW)", 32.8998, -97.0403, -6, "high"
    ),
    "KXHIGHTDC": DailyWeatherStation(
        "KXHIGHTDC", "KDCA", "Washington DC (DCA)", 38.8512, -77.0402, -5, "high"
    ),
    "KXHIGHTBOS": DailyWeatherStation(
        "KXHIGHTBOS", "KBOS", "Boston (BOS)", 42.3656, -71.0096, -5, "high"
    ),
    "KXHIGHTATL": DailyWeatherStation(
        "KXHIGHTATL", "KATL", "Atlanta (ATL)", 33.6407, -84.4277, -5, "high"
    ),
    "KXHIGHTSFO": DailyWeatherStation(
        "KXHIGHTSFO", "KSFO", "San Francisco (SFO)", 37.6213, -122.3790, -8, "high"
    ),
    "KXHIGHTSEA": DailyWeatherStation(
        "KXHIGHTSEA", "KSEA", "Seattle (SEA)", 47.4502, -122.3088, -8, "high"
    ),
    "KXHIGHTLV": DailyWeatherStation(
        "KXHIGHTLV", "KLAS", "Las Vegas (LAS)", 36.0840, -115.1537, -8, "high"
    ),
    "KXHIGHTPHX": DailyWeatherStation(
        "KXHIGHTPHX", "KPHX", "Phoenix (PHX)", 33.4342, -112.0116, -7, "high"
    ),
    "KXHIGHPHIL": DailyWeatherStation(
        "KXHIGHPHIL", "KPHL", "Philadelphia (PHL)", 39.8729, -75.2437, -5, "high"
    ),
    "KXHOUHIGH": DailyWeatherStation(
        "KXHOUHIGH", "KHOU", "Houston (HOU)", 29.6454, -95.2789, -6, "high"
    ),
    "KXHIGHTSAN": DailyWeatherStation(
        "KXHIGHTSAN", "KSAN", "San Diego (SAN)", 32.7338, -117.1933, -8, "high"
    ),
    "KXHIGHTSDF": DailyWeatherStation(
        "KXHIGHTSDF", "KSDF", "Louisville (SDF)", 38.1744, -85.7360, -5, "high"
    ),
    # Daily Low series
    "KXLOWTNYC": DailyWeatherStation(
        "KXLOWTNYC", "KNYC", "New York City (Central Park)", 40.7789, -73.9692, -5, "low"
    ),
    "KXLOWCHI": DailyWeatherStation(
        "KXLOWCHI", "KMDW", "Chicago (Midway)", 41.7868, -87.7522, -6, "low"
    ),
    "KXLOWLAX": DailyWeatherStation(
        "KXLOWLAX", "KLAX", "Los Angeles (LAX)", 33.9425, -118.4081, -8, "low"
    ),
    "KXLOWPHIL": DailyWeatherStation(
        "KXLOWPHIL", "KPHL", "Philadelphia (PHL)", 39.8729, -75.2437, -5, "low"
    ),
    "KXLOWTDEN": DailyWeatherStation(
        "KXLOWTDEN", "KDEN", "Denver (DEN)", 39.8561, -104.6737, -7, "low"
    ),
    "KXLOWTEWR": DailyWeatherStation(
        "KXLOWTEWR", "KEWR", "Newark (EWR)", 40.6895, -74.1745, -5, "low"
    ),
    "KXLOWTTTN": DailyWeatherStation(
        "KXLOWTTTN", "KTTN", "Trenton (TTN)", 40.2767, -74.8135, -5, "low"
    ),
    "KXLOWTSDF": DailyWeatherStation(
        "KXLOWTSDF", "KSDF", "Louisville (SDF)", 38.1744, -85.7360, -5, "low"
    ),
    "KXLOWTKSAN": DailyWeatherStation(
        "KXLOWTKSAN", "KSAN", "San Diego (SAN)", 32.7338, -117.1933, -8, "low"
    ),
}


def is_daily_series(series_or_station: str) -> bool:
    """Return True if the ticker corresponds to a registered Kalshi daily high/low series."""
    key = series_or_station.strip().upper()
    return key in DAILY_STATIONS


def resolve_daily_station(series_ticker: str) -> DailyWeatherStation:
    """Resolve a Kalshi daily high/low series ticker to its NWS CLI station."""
    key = series_ticker.strip().upper()
    if key in DAILY_STATIONS:
        return DAILY_STATIONS[key]
    supported = ", ".join(sorted(DAILY_STATIONS.keys()))
    raise ValueError(f"Unknown daily temperature series '{series_ticker}'. Supported: {supported}")


def parse_daily_event_date(event_id: str) -> date | None:
    """Parse target calendar date from a Kalshi daily event ticker (e.g. KXHIGHNY-26DEC10)."""
    match = _EVENT_DATE_RE.search(event_id.upper())
    if not match:
        return None
    yy_str, mon_str, dd_str = match.groups()
    month = _MONTH_MAP.get(mon_str)
    if month is None:
        return None
    try:
        return date(2000 + int(yy_str), month, int(dd_str))
    except ValueError:
        return None


def lst_day_utc_bounds(target_date: date, std_utc_offset_hours: int) -> tuple[datetime, datetime]:
    """Return [start_utc, end_utc) for a target date's Local Standard Time (LST) day."""
    offset = timedelta(hours=std_utc_offset_hours)
    start_utc = datetime(target_date.year, target_date.month, target_date.day, tzinfo=UTC) - offset
    end_utc = start_utc + timedelta(days=1)
    return start_utc, end_utc


@dataclass(frozen=True)
class ObservedDayExtremes:
    """Observed temperature extremes so far within the target NWS CLI LST day."""

    station_id: str
    target_date: date
    observed_max_f: float | None
    observed_min_f: float | None
    n_obs: int
    latest_obs_utc: datetime | None


@dataclass(frozen=True)
class DailyForecastSnapshot:
    """Combined observed-so-far + remaining-hours multi-model forecast for a daily high/low."""

    station: DailyWeatherStation
    target_date: date
    observed: ObservedDayExtremes
    remaining_mean_f: float | None
    remaining_sigma_f: float
    model_extremes_f: dict[str, float]
    hours_remaining: float
    expected_final_f: float


def _c_to_f(temp_c: float) -> float:
    return temp_c * 9.0 / 5.0 + 32.0


async def fetch_observed_day_extremes(
    station: DailyWeatherStation,
    target_date: date,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 10.0,
) -> ObservedDayExtremes:
    """Fetch METAR observations from AviationWeather and extract max/min for the target LST day."""
    day_start_utc, day_end_utc = lst_day_utc_bounds(target_date, station.std_utc_offset_hours)
    now_utc = datetime.now(UTC)
    if now_utc < day_start_utc:
        # Target day hasn't started yet (e.g., tomorrow's market)
        return ObservedDayExtremes(
            station_id=station.station_id,
            target_date=target_date,
            observed_max_f=None,
            observed_min_f=None,
            n_obs=0,
            latest_obs_utc=None,
        )

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await client.get(
            _AWC_METAR_URL,
            params={"ids": station.station_id, "format": "json", "hours": "30"},
        )
        resp.raise_for_status()
        rows = resp.json() if resp.content else []
    except Exception as exc:
        logger.warning("METAR fetch failed for %s: %s", station.station_id, exc)
        rows = []
    finally:
        if owns_client:
            await client.aclose()

    temps_f: list[float] = []
    max_candidates: list[float] = []
    min_candidates: list[float] = []
    latest_dt: datetime | None = None

    for row in rows if isinstance(rows, list) else []:
        obs_epoch = row.get("obsTime")
        if obs_epoch is None:
            continue
        obs_dt = datetime.fromtimestamp(float(obs_epoch), tz=UTC)
        if not (day_start_utc <= obs_dt < day_end_utc):
            continue
        if latest_dt is None or obs_dt > latest_dt:
            latest_dt = obs_dt

        temp_c = row.get("temp")
        if temp_c is not None:
            tf = _c_to_f(float(temp_c))
            temps_f.append(tf)
            max_candidates.append(tf)
            min_candidates.append(tf)
        # Include 6-hour max/min groups when reported at least 6h into the LST day
        if obs_dt >= day_start_utc + timedelta(hours=6):
            max_t = row.get("maxT")
            if max_t is not None:
                max_candidates.append(_c_to_f(float(max_t)))
            min_t = row.get("minT")
            if min_t is not None:
                min_candidates.append(_c_to_f(float(min_t)))

    return ObservedDayExtremes(
        station_id=station.station_id,
        target_date=target_date,
        observed_max_f=max(max_candidates) if max_candidates else None,
        observed_min_f=min(min_candidates) if min_candidates else None,
        n_obs=len(temps_f),
        latest_obs_utc=latest_dt,
    )


async def fetch_daily_hourly_forecast(
    station: DailyWeatherStation,
    target_date: date,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 12.0,
    now_utc: datetime | None = None,
) -> tuple[dict[str, float], float]:
    """Fetch multi-model Open-Meteo hourly forecast and return remaining-day extremes per model.

    Uses a 20-minute disk cache with 3-hour stale fallback on HTTP 429 rate-limiting.
    Returns `(model_extremes_f, hours_remaining)`.
    """
    now = now_utc or datetime.now(UTC)
    day_start_utc, day_end_utc = lst_day_utc_bounds(target_date, station.std_utc_offset_hours)
    hours_remaining = max(0.0, (day_end_utc - max(now, day_start_utc)).total_seconds() / 3600.0)

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE_DIR / f"open_meteo_daily_{station.station_id}.json"

    payload: dict[str, object] | None = None
    if cache_path.exists():
        age_sec = time.time() - cache_path.stat().st_mtime
        if age_sec < 1200.0:
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                payload = None

    if payload is None:
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(timeout=timeout)
        try:
            resp = await client.get(
                _OPEN_METEO_FORECAST_URL,
                params={
                    "latitude": f"{station.lat:.4f}",
                    "longitude": f"{station.lon:.4f}",
                    "hourly": "temperature_2m",
                    "models": "best_match,gfs_seamless,ecmwf_ifs025",
                    "temperature_unit": "fahrenheit",
                    "timezone": "UTC",
                    "forecast_days": "3",
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception as exc:
            if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 10800.0:
                logger.warning("Open-Meteo daily fetch failed (%s); using stale cache.", exc)
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                raise
        finally:
            if owns_client:
                await client.aclose()

    hourly = payload.get("hourly", {}) if isinstance(payload, dict) else {}
    if not isinstance(hourly, dict):
        return {}, hours_remaining

    times_raw = hourly.get("time", [])
    if not isinstance(times_raw, list):
        return {}, hours_remaining

    # Identify all temperature series returned (one per requested model)
    temp_keys = [k for k in hourly if k.startswith("temperature_2m")]
    model_extremes: dict[str, float] = {}

    cutoff_start = max(day_start_utc, now - timedelta(minutes=30))
    for key in temp_keys:
        vals = hourly.get(key, [])
        if not isinstance(vals, list):
            continue
        rem_temps: list[float] = []
        for ts_str, val in zip(times_raw, vals, strict=False):
            if val is None or not isinstance(ts_str, str):
                continue
            dt = datetime.fromisoformat(ts_str).replace(tzinfo=UTC)
            if cutoff_start <= dt < day_end_utc:
                rem_temps.append(float(val))
        if rem_temps:
            label = key.replace("temperature_2m_", "") if "_" in key[14:] else "best_match"
            model_extremes[label] = max(rem_temps) if station.metric == "high" else min(rem_temps)

    return model_extremes, hours_remaining


def _normal_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 1e-9:
        return 1.0 if x >= mu else 0.0
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))


def daily_extreme_cdf(
    x: float,
    metric: Literal["high", "low"],
    observed_extreme_f: float | None,
    remaining_mean_f: float | None,
    remaining_sigma_f: float,
) -> float:
    """Evaluate P(Y <= x) for daily high max(O_max, F_rem) or daily low min(O_min, F_rem)."""
    if metric == "high":
        # High is already locked in at >= observed_extreme_f
        if observed_extreme_f is not None and x < observed_extreme_f:
            return 0.0
        if remaining_mean_f is None:
            if observed_extreme_f is None:
                return 0.5
            return 1.0 if x >= observed_extreme_f else 0.0
        return _normal_cdf(x, remaining_mean_f, remaining_sigma_f)
    else:
        # Low is already locked in at <= observed_extreme_f
        if observed_extreme_f is not None and x >= observed_extreme_f:
            return 1.0
        if remaining_mean_f is None:
            if observed_extreme_f is None:
                return 0.5
            return 1.0 if x >= observed_extreme_f else 0.0
        return _normal_cdf(x, remaining_mean_f, remaining_sigma_f)


def compute_bucket_probability(
    rung: MarketRung,
    metric: Literal["high", "low"],
    observed_extreme_f: float | None,
    remaining_mean_f: float | None,
    remaining_sigma_f: float,
) -> float:
    """Compute YES probability for a Kalshi daily whole-°F bucket/tail contract.

    Uses 0.5°F continuity correction for NWS CLI whole-degree integer rounding:
    - `less` (< C, i.e. Y <= C - 1): P(Y <= C - 0.5)
    - `between` (F to C inclusive): P(Y <= C + 0.5) - P(Y <= F - 0.5)
    - `greater` (> F, i.e. Y >= F + 1): 1 - P(Y <= F + 0.5)
    """
    if rung.strike_type == "less":
        cap = rung.cap_threshold if rung.cap_threshold is not None else rung.threshold
        prob = daily_extreme_cdf(
            cap - 0.5, metric, observed_extreme_f, remaining_mean_f, remaining_sigma_f
        )
    elif rung.strike_type == "between":
        floor = rung.threshold
        cap = rung.cap_threshold if rung.cap_threshold is not None else rung.threshold + 1.0
        p_hi = daily_extreme_cdf(
            cap + 0.5, metric, observed_extreme_f, remaining_mean_f, remaining_sigma_f
        )
        p_lo = daily_extreme_cdf(
            floor - 0.5, metric, observed_extreme_f, remaining_mean_f, remaining_sigma_f
        )
        prob = max(0.0, p_hi - p_lo)
    else:  # greater
        prob = max(
            0.0,
            1.0
            - daily_extreme_cdf(
                rung.threshold + 0.5,
                metric,
                observed_extreme_f,
                remaining_mean_f,
                remaining_sigma_f,
            ),
        )
    return float(min(1.0, max(0.0, prob)))


def build_daily_forecast_snapshot(
    station: DailyWeatherStation,
    target_date: date,
    observed: ObservedDayExtremes,
    model_extremes_f: dict[str, float],
    hours_remaining: float,
) -> DailyForecastSnapshot:
    """Combine observed-so-far extremes with multi-model remaining-hours forecast."""
    obs_ext = observed.observed_max_f if station.metric == "high" else observed.observed_min_f
    if model_extremes_f:
        vals = list(model_extremes_f.values())
        rem_mean = sum(vals) / len(vals)
        model_std = (
            math.sqrt(sum((v - rem_mean) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
        )
    else:
        rem_mean = None
        model_std = 0.0

    # Base forecast uncertainty scales smoothly with hours remaining in the LST day
    if hours_remaining >= 24.0:
        base_sigma = 2.4
    elif hours_remaining >= 12.0:
        base_sigma = 1.6
    elif hours_remaining >= 6.0:
        base_sigma = 1.1
    elif hours_remaining > 0.0:
        base_sigma = 0.65
    else:
        base_sigma = 0.25

    sigma = max(base_sigma, model_std * 1.15)

    if obs_ext is not None and rem_mean is not None:
        expected = max(obs_ext, rem_mean) if station.metric == "high" else min(obs_ext, rem_mean)
    elif rem_mean is not None:
        expected = rem_mean
    elif obs_ext is not None:
        expected = obs_ext
    else:
        expected = 0.0

    return DailyForecastSnapshot(
        station=station,
        target_date=target_date,
        observed=observed,
        remaining_mean_f=rem_mean,
        remaining_sigma_f=sigma,
        model_extremes_f=model_extremes_f,
        hours_remaining=hours_remaining,
        expected_final_f=expected,
    )


def build_daily_forecast_distribution(
    event_id: str,
    rungs: list[MarketRung],
    snapshot: DailyForecastSnapshot,
    generated_at: datetime | None = None,
) -> ForecastDistribution:
    """Build a ForecastDistribution with exact `market_probs` for all daily bucket/tail rungs."""
    obs_ext = (
        snapshot.observed.observed_max_f
        if snapshot.station.metric == "high"
        else snapshot.observed.observed_min_f
    )
    market_probs: dict[str, float] = {}
    for rung in rungs:
        market_probs[rung.market_id] = compute_bucket_probability(
            rung=rung,
            metric=snapshot.station.metric,
            observed_extreme_f=obs_ext,
            remaining_mean_f=snapshot.remaining_mean_f,
            remaining_sigma_f=snapshot.remaining_sigma_f,
        )

    # Also populate a valid survival ladder around expected_final_f for schema compatibility
    ref = round(snapshot.expected_final_f, 2)
    deltas = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
    surv = [
        float(
            min(
                1.0,
                max(
                    0.0,
                    1.0
                    - daily_extreme_cdf(
                        ref + d - 0.5,
                        snapshot.station.metric,
                        obs_ext,
                        snapshot.remaining_mean_f,
                        snapshot.remaining_sigma_f,
                    ),
                ),
            )
        )
        for d in deltas
    ]
    # Enforce exact monotonicity
    for i in range(1, len(surv)):
        if surv[i] > surv[i - 1]:
            surv[i] = surv[i - 1]
    pmf = [max(0.0, 1.0 - surv[0])]
    for i in range(1, len(surv)):
        pmf.append(max(0.0, surv[i - 1] - surv[i]))
    pmf.append(max(0.0, surv[-1]))
    pmf_total = sum(pmf)
    if pmf_total > 0:
        pmf = [q / pmf_total for q in pmf]

    return ForecastDistribution(
        event_id=event_id,
        source=f"daily_{snapshot.station.metric}_ensemble",
        reference_value=ref,
        deltas=deltas,
        survival_probs=surv,
        pmf_probs=pmf,
        generated_at=generated_at or datetime.now(UTC),
        market_probs=market_probs,
        metadata={
            "station_id": snapshot.station.station_id,
            "target_date": snapshot.target_date.isoformat(),
            "observed_extreme_f": obs_ext,
            "remaining_mean_f": snapshot.remaining_mean_f,
            "remaining_sigma_f": snapshot.remaining_sigma_f,
            "hours_remaining": round(snapshot.hours_remaining, 2),
        },
    )

#!/usr/bin/env python3
"""Validation suite: Adversarial Market-Maker Stress Test + Historical NOAA/METAR Calibration."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

# Ensure project root is importable when invoked as `python scripts/run_validation.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import (  # noqa: E402
    EventDrivenBacktester,
    HistoricalEventReplay,
    build_synthetic_opening_books,
)
from src.data.features import (  # noqa: E402
    BaselineForecast,
    DisagreementFeatureBuilder,
    FeatureSnapshot,
    LiveSensorReading,
)
from src.data.feeds import SyntheticWeatherGenerator  # noqa: E402
from src.data.live_feeds import DEFAULT_HTTP_HEADERS, OPEN_METEO_URL, resolve_station  # noqa: E402
from src.execution.edge import KalshiFeeModel  # noqa: E402
from src.models.base import DEFAULT_DELTAS  # noqa: E402
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser  # noqa: E402
from src.models.ensemble import DEFAULT_ENSEMBLE_WEIGHTS, LogOddsEnsemble, evaluate_calibration  # noqa: E402
from src.models.ladder_xgb import LadderXGBModel  # noqa: E402
from src.models.nn_model import LadderMLPModel  # noqa: E402
from src.schemas import RiskLimits  # noqa: E402

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
SKY_COVER_MAP: dict[str, float] = {
    "CLR": 0.0,
    "SKC": 0.0,
    "FEW": 0.25,
    "SCT": 0.50,
    "BKN": 0.75,
    "OVC": 1.0,
    "VV": 1.0,
}


@dataclass(frozen=True)
class HistoricalSample:
    """Aligned hourly historical observation + HRRR/NBM forecast sample."""

    snapshot: FeatureSnapshot
    realized_value: float
    realized_delta: float
    nbm_mean: float
    nbm_std: float


def run_adversarial_stress_test(
    n_oos_events: int = 200,
    n_train_events: int = 300,
    seed: int = 42,
) -> None:
    """Run EventDrivenBacktester on OOS synthetic events against 5 adversarial MM regimes."""
    total_events = n_train_events + n_oos_events
    gen = SyntheticWeatherGenerator(station_id="KLAX", seed=seed)
    dataset = gen.generate(n_events=total_events)

    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(dataset.snapshots)
    y = dataset.realized_deltas

    X_train, y_train = X[:n_train_events], y[:n_train_events]
    X_test = X[n_train_events:]
    test_snaps = dataset.snapshots[n_train_events:]

    ladder = LadderXGBModel(
        deltas=DEFAULT_DELTAS,
        xgb_params={"n_estimators": 80, "max_depth": 3},
        random_state=seed,
    ).fit(X_train, y_train)
    nn_model = LadderMLPModel(
        deltas=DEFAULT_DELTAS,
        epochs=45,
        batch_size=32,
        random_state=seed,
    ).fit(X_train, y_train)
    ensemble = LogOddsEnsemble(weights=DEFAULT_ENSEMBLE_WEIGHTS)

    # Pre-compute OOS blended forecasts once across all 200 events
    blended_forecasts = []
    for i, snap in enumerate(test_snaps):
        dist_l = ladder.predict_distribution(
            X_test[i], event_id=snap.event_id, reference_value=snap.live.actual_value
        )
        dist_n = nn_model.predict_distribution(
            X_test[i], event_id=snap.event_id, reference_value=snap.live.actual_value
        )
        dist_b = GaussianBenchmarkAdapter(
            mean=float(dataset.benchmark_means[n_train_events + i]),
            std=float(dataset.benchmark_stds[n_train_events + i]),
        ).to_distribution(
            event_id=snap.event_id,
            reference_value=snap.live.actual_value,
            deltas=DEFAULT_DELTAS,
        )
        blended_forecasts.append(
            ensemble.blend_distributions(
                {"ladder": dist_l, "nn": dist_n, "benchmark": dist_b}
            )
        )

    # Fixed per-event spread (2c-5c -> half_spread in [0.01, 0.025]) and depth (20-100 lots)
    mm_rng = np.random.default_rng(seed + 100)
    half_spreads = mm_rng.uniform(0.010, 0.025, size=n_oos_events)
    lot_depths = mm_rng.integers(20, 101, size=n_oos_events)

    regimes: list[tuple[str, float, str]] = [
        ("Naive HRRR", 0.0, "hrrr"),
        ("NBM-Informed", 0.0, "nbm"),
        ("50/50 NBM+Oracle", 0.50, "nbm"),
        ("70% Oracle", 0.70, "nbm"),
        ("90% Oracle", 0.90, "nbm"),
    ]

    risk_limits = RiskLimits(
        max_lots_per_trade=100,
        max_lots_per_rung=100,
        max_lots_per_event=500,
        daily_max_loss_usd=500.0,
        min_net_edge=0.10,
    )
    backtester = EventDrivenBacktester(fee_model=KalshiFeeModel(), risk_limits=risk_limits)

    print("=" * 108)
    print(
        f"ADVERSARIAL MARKET-MAKER STRESS TEST "
        f"({n_oos_events} OOS events | 2c-5c spreads | 20-100 lot depth)"
    )
    print("=" * 108)
    print(
        f"{'MM Regime':<18s} | {'Trades':>6s} | {'Lots':>6s} | {'Net P&L':>10s} | "
        f"{'Win%':>6s} | {'Sharpe':>6s} | {'MaxDD':>9s} | {'r(E,R)':>7s} | "
        f"{'ModBS':>7s} | {'MktBS':>7s}"
    )
    print("-" * 108)

    for label, oracle_weight, base_kind in regimes:
        replays: list[HistoricalEventReplay] = []
        for i, snap in enumerate(test_snaps):
            idx = n_train_events + i
            open_time = snap.target_time - timedelta(hours=1)
            realized_val = float(dataset.realized_values[idx])
            nbm_mean = float(dataset.benchmark_means[idx])
            nbm_std = float(dataset.benchmark_stds[idx])
            hrrr_mean = float(snap.baseline.target_value_forecast)

            if base_kind == "hrrr":
                mm_mean = hrrr_mean
                mm_std = 1.0
            else:
                mm_mean = (1.0 - oracle_weight) * nbm_mean + oracle_weight * realized_val
                mm_std = max(0.55, (1.0 - oracle_weight) * nbm_std + oracle_weight * 0.55)

            books = build_synthetic_opening_books(
                event_id=snap.event_id,
                open_time=open_time,
                reference_value=snap.live.actual_value,
                deltas=list(DEFAULT_DELTAS),
                mm_mean=mm_mean,
                mm_std=mm_std,
                half_spread=float(half_spreads[i]),
                lot_depth=int(lot_depths[i]),
            )
            replays.append(
                HistoricalEventReplay(
                    event_id=snap.event_id,
                    open_time=open_time,
                    settlement_time=snap.target_time,
                    realized_value=realized_val,
                    forecast=blended_forecasts[i],
                    orderbook_snapshots=books,
                )
            )

        report = backtester.run(replays)
        corr_str = (
            f"{report.edge_realized_corr_pearson:+.3f}"
            if report.edge_realized_corr_pearson is not None
            else "   N/A "
        )
        mod_bs = (
            f"{report.model_brier_score:.4f}"
            if report.model_brier_score is not None
            else "  N/A "
        )
        mkt_bs = (
            f"{report.market_brier_score:.4f}"
            if report.market_brier_score is not None
            else "  N/A "
        )
        print(
            f"{label:<18s} | {report.total_trades:6d} | {report.total_contracts:6d} | "
            f"${report.net_pnl_usd:9,.2f} | {report.win_rate:5.1%} | "
            f"{report.daily_sharpe:6.2f} | ${report.max_drawdown_usd:8,.2f} | "
            f"{corr_str:>7s} | {mod_bs:>7s} | {mkt_bs:>7s}"
        )
    print()


def _iem_station_code(icao: str) -> str:
    """Convert 4-letter CONUS ICAO code (e.g. KLAX, KNYC) to 3-letter IEM ASOS station ID."""
    code = icao.strip().upper()
    if len(code) == 4 and code.startswith("K"):
        return code[1:]
    return code


def _parse_float(val: str | None) -> float | None:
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


async def fetch_iem_asos_hourly(
    client: httpx.AsyncClient,
    station_id: str,
    start_dt: datetime,
    end_dt: datetime,
) -> dict[datetime, dict[str, float]]:
    """Fetch hourly ASOS/METAR observations from IEM and bucket by nearest :00 UTC hour."""
    asos_id = _iem_station_code(station_id)
    params: tuple[tuple[str, str], ...] = (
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
    resp = await client.get(IEM_ASOS_URL, params=params)
    resp.raise_for_status()

    hourly_obs: dict[datetime, tuple[float, dict[str, float]]] = {}
    reader = csv.DictReader(io.StringIO(resp.text))
    for row in reader:
        valid_raw = row.get("valid")
        tmpf = _parse_float(row.get("tmpf"))
        if not valid_raw or tmpf is None:
            continue
        dt = datetime.strptime(valid_raw.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        # Routine METARs at :51-:55 belong to the upcoming :00 hour
        bucket_hour = (dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        dist_sec = abs((bucket_hour - dt).total_seconds())

        dwpf = _parse_float(row.get("dwpf"))
        sknt = _parse_float(row.get("sknt"))
        sky_code = (row.get("skyc1") or "").strip().upper()
        cloud_cover = SKY_COVER_MAP.get(sky_code, 0.0)

        obs_dict = {
            "tmpf": tmpf,
            "dwpf": dwpf if dwpf is not None else tmpf - 10.0,
            "sknt": sknt if sknt is not None else 0.0,
            "cloud_cover": cloud_cover,
        }
        prev = hourly_obs.get(bucket_hour)
        if prev is None or dist_sec < prev[0]:
            hourly_obs[bucket_hour] = (dist_sec, obs_dict)

    return {hr: payload for hr, (_, payload) in hourly_obs.items()}


async def fetch_open_meteo_history(
    client: httpx.AsyncClient,
    station_id: str,
    past_days: int,
) -> dict[datetime, dict[str, float]]:
    """Fetch historical hourly HRRR + NBM forecasts from Open-Meteo."""
    station = resolve_station(station_id)
    params = {
        "latitude": f"{station.latitude:.4f}",
        "longitude": f"{station.longitude:.4f}",
        "hourly": "temperature_2m,cloud_cover,dew_point_2m,wind_speed_10m,shortwave_radiation",
        "models": "ncep_hrrr_conus,ncep_nbm_conus",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "kn",
        "timezone": "GMT",
        "past_days": str(past_days),
        "forecast_days": "1",
    }
    resp = await client.get(OPEN_METEO_URL, params=params)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    raw_times = hourly.get("time", [])

    hrrr_t = hourly.get("temperature_2m_ncep_hrrr_conus", [])
    nbm_t = hourly.get("temperature_2m_ncep_nbm_conus", [])
    hrrr_cc = hourly.get("cloud_cover_ncep_hrrr_conus", [])
    hrrr_dp = hourly.get("dew_point_2m_ncep_hrrr_conus", [])
    hrrr_ws = hourly.get("wind_speed_10m_ncep_hrrr_conus", [])
    hrrr_sw = hourly.get("shortwave_radiation_ncep_hrrr_conus", [])

    out: dict[datetime, dict[str, float]] = {}
    for idx, t_raw in enumerate(raw_times):
        t_val = hrrr_t[idx] if idx < len(hrrr_t) else None
        nbm_val = nbm_t[idx] if idx < len(nbm_t) else None
        if t_val is None or nbm_val is None:
            continue
        dt = datetime.fromisoformat(str(t_raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        cc_raw = hrrr_cc[idx] if idx < len(hrrr_cc) and hrrr_cc[idx] is not None else 0.0
        dp_raw = (
            hrrr_dp[idx]
            if idx < len(hrrr_dp) and hrrr_dp[idx] is not None
            else float(t_val) - 10.0
        )
        ws_raw = hrrr_ws[idx] if idx < len(hrrr_ws) and hrrr_ws[idx] is not None else 0.0
        sw_raw = hrrr_sw[idx] if idx < len(hrrr_sw) and hrrr_sw[idx] is not None else 0.0
        cc_frac = float(cc_raw) * 0.01
        solar_flux = (
            min(1.0, max(0.0, float(sw_raw) / 900.0))
            if float(sw_raw) > 0
            else max(0.0, 1.0 - cc_frac)
        )

        out[dt] = {
            "hrrr_temp": float(t_val),
            "nbm_temp": float(nbm_val),
            "cloud_cover": cc_frac,
            "dewpoint": float(dp_raw),
            "wind_speed": float(ws_raw),
            "solar_flux": solar_flux,
        }
    return out


async def build_historical_samples(
    station_id: str,
    days: int,
) -> list[HistoricalSample]:
    """Fetch and align IEM ASOS METAR + Open-Meteo HRRR/NBM into chronological samples."""
    end_dt = datetime.now(UTC)
    start_dt = end_dt - timedelta(days=days + 1)

    async with httpx.AsyncClient(timeout=30.0, headers=DEFAULT_HTTP_HEADERS) as client:
        obs_by_hr, om_by_hr = await asyncio.gather(
            fetch_iem_asos_hourly(client, station_id, start_dt, end_dt),
            fetch_open_meteo_history(client, station_id, past_days=days),
        )

    common_hours = sorted(set(obs_by_hr.keys()) & set(om_by_hr.keys()))
    samples: list[HistoricalSample] = []

    for target_hr in common_hours:
        open_hr = target_hr - timedelta(hours=1)
        if open_hr not in obs_by_hr or open_hr not in om_by_hr:
            continue

        live_obs = obs_by_hr[open_hr]
        target_obs = obs_by_hr[target_hr]
        hrrr_open = om_by_hr[open_hr]
        hrrr_target = om_by_hr[target_hr]

        recent_vals: list[float] = []
        for lag in (3, 2, 1):
            lag_hr = open_hr - timedelta(hours=lag)
            if lag_hr in obs_by_hr:
                recent_vals.append(obs_by_hr[lag_hr]["tmpf"])

        is_day = 7 <= target_hr.hour <= 18
        live_solar = max(0.0, 1.0 - live_obs["cloud_cover"]) if is_day else 0.0

        snap = FeatureSnapshot(
            event_id=f"HIST-{station_id}-{target_hr.strftime('%Y%m%d%H')}",
            station_id=station_id,
            target_time=target_hr,
            baseline=BaselineForecast(
                source="noaa_hrrr_conus",
                issued_at=open_hr,
                current_value_forecast=hrrr_open["hrrr_temp"],
                target_value_forecast=hrrr_target["hrrr_temp"],
                forecast_std=1.0,
                covariates={
                    "cloud_cover": hrrr_open["cloud_cover"],
                    "dewpoint": hrrr_open["dewpoint"],
                    "wind_speed": hrrr_open["wind_speed"],
                    "solar_flux": hrrr_open["solar_flux"],
                },
            ),
            live=LiveSensorReading(
                station_id=station_id,
                observed_at=open_hr,
                actual_value=live_obs["tmpf"],
                recent_values=recent_vals,
                covariates={
                    "cloud_cover": live_obs["cloud_cover"],
                    "dewpoint": live_obs["dwpf"],
                    "wind_speed": live_obs["sknt"],
                    "solar_flux": live_solar,
                },
            ),
        )

        realized_val = target_obs["tmpf"]
        realized_delta = realized_val - live_obs["tmpf"]
        samples.append(
            HistoricalSample(
                snapshot=snap,
                realized_value=realized_val,
                realized_delta=realized_delta,
                nbm_mean=hrrr_target["nbm_temp"],
                nbm_std=1.5,
            )
        )

    return samples


async def run_historical_calibration(
    stations: list[str],
    days: int = 60,
    seed: int = 42,
) -> None:
    """Fetch 60d historical METAR + HRRR/NBM, split 60/15/25, fit models & ensemble, report OOS."""
    print("=" * 108)
    print(
        f"REAL HISTORICAL NOAA/METAR CALIBRATION ({days} days | "
        f"Stations: {', '.join(stations)} | Split: 60% train / 15% val / 25% OOS test)"
    )
    print("=" * 108)

    builder = DisagreementFeatureBuilder()

    for station_id in stations:
        samples = await build_historical_samples(station_id=station_id, days=days)
        n = len(samples)
        if n < 50:
            print(f"[{station_id}] Insufficient aligned samples ({n}); skipping.")
            continue

        X = builder.transform_batch([s.snapshot for s in samples])
        y = np.array([s.realized_delta for s in samples], dtype=np.float64)
        refs = np.array([s.snapshot.live.actual_value for s in samples], dtype=np.float64)
        hrrr_means = np.array(
            [s.snapshot.baseline.target_value_forecast for s in samples], dtype=np.float64
        )
        nbm_means = np.array([s.nbm_mean for s in samples], dtype=np.float64)
        nbm_stds = np.array([s.nbm_std for s in samples], dtype=np.float64)

        tr_end = int(0.60 * n)
        val_end = int(0.75 * n)

        X_train, y_train = X[:tr_end], y[:tr_end]
        X_val, y_val = X[tr_end:val_end], y[tr_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]

        ladder = LadderXGBModel(
            deltas=DEFAULT_DELTAS,
            xgb_params={"n_estimators": 80, "max_depth": 3},
            random_state=seed,
        ).fit(X_train, y_train)
        nn_model = LadderMLPModel(
            deltas=DEFAULT_DELTAS,
            epochs=50,
            batch_size=32,
            random_state=seed,
        ).fit(X_train, y_train)

        # Validation survival matrices for LogOddsEnsemble CRPS weight optimization
        val_surv_l = ladder.predict_survival(X_val)
        val_surv_n = nn_model.predict_survival(X_val)
        val_surv_nbm = NBMStationBulletinParser.batch_survival_from_normal(
            means=nbm_means[tr_end:val_end],
            stds=nbm_stds[tr_end:val_end],
            reference_values=refs[tr_end:val_end],
            deltas=DEFAULT_DELTAS,
        )
        ensemble = LogOddsEnsemble.fit_weights(
            {"ladder": val_surv_l, "nn": val_surv_n, "benchmark": val_surv_nbm},
            deltas=DEFAULT_DELTAS,
            realized_deltas=y_val,
            objective="crps",
        )

        # Out-of-sample evaluation
        test_surv_l = ladder.predict_survival(X_test)
        test_surv_n = nn_model.predict_survival(X_test)
        test_surv_hrrr = NBMStationBulletinParser.batch_survival_from_normal(
            means=hrrr_means[val_end:],
            stds=np.full(len(y_test), 1.0, dtype=np.float64),
            reference_values=refs[val_end:],
            deltas=DEFAULT_DELTAS,
        )
        test_surv_nbm = NBMStationBulletinParser.batch_survival_from_normal(
            means=nbm_means[val_end:],
            stds=nbm_stds[val_end:],
            reference_values=refs[val_end:],
            deltas=DEFAULT_DELTAS,
        )
        test_surv_blend, _ = ensemble.blend_survival_arrays(
            {"ladder": test_surv_l, "nn": test_surv_n, "benchmark": test_surv_nbm}
        )

        cal_hrrr = evaluate_calibration(test_surv_hrrr, DEFAULT_DELTAS, y_test)
        cal_nbm = evaluate_calibration(test_surv_nbm, DEFAULT_DELTAS, y_test)
        cal_xgb = evaluate_calibration(test_surv_l, DEFAULT_DELTAS, y_test)
        cal_mlp = evaluate_calibration(test_surv_n, DEFAULT_DELTAS, y_test)
        cal_blend = evaluate_calibration(test_surv_blend, DEFAULT_DELTAS, y_test)

        t_start = samples[val_end].snapshot.target_time.strftime("%Y-%m-%d")
        t_end = samples[-1].snapshot.target_time.strftime("%Y-%m-%d")
        w_str = ", ".join(f"{k}={v:.3f}" for k, v in ensemble.weights.items())
        print(
            f"\nStation {station_id} | Aligned hours: {n} "
            f"(train={tr_end}, val={val_end - tr_end}, test={len(y_test)} [{t_start}..{t_end}])"
        )
        print(f"Fitted CRPS Ensemble Weights: {w_str}")
        print(f"{'Model':<20s} | {'Brier':>8s} | {'CRPS':>8s} | {'LogLoss':>8s}")
        print("-" * 54)
        for name, cal in [
            ("HRRR Baseline", cal_hrrr),
            ("NBM Baseline", cal_nbm),
            ("Ladder XGB", cal_xgb),
            ("PyTorch MLP", cal_mlp),
            ("Log-Odds Ensemble", cal_blend),
        ]:
            print(
                f"{name:<20s} | {cal.brier_score:8.4f} | {cal.crps:8.4f} | {cal.log_loss:8.4f}"
            )
    print()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adversarial MM stress test and real historical NOAA/METAR calibration."
    )
    parser.add_argument(
        "--oos-events", type=int, default=200, help="OOS synthetic events (default: 200)."
    )
    parser.add_argument(
        "--train-events", type=int, default=300, help="Train synthetic events (default: 300)."
    )
    parser.add_argument(
        "--days", type=int, default=60, help="Historical days to fetch (default: 60)."
    )
    parser.add_argument(
        "--stations",
        nargs="+",
        default=["KLAX", "KNYC"],
        help="ICAO stations for historical calibration (default: KLAX KNYC).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--skip-stress", action="store_true", help="Skip adversarial MM stress test."
    )
    parser.add_argument(
        "--skip-historical", action="store_true", help="Skip historical calibration."
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.skip_stress:
        run_adversarial_stress_test(
            n_oos_events=args.oos_events,
            n_train_events=args.train_events,
            seed=args.seed,
        )
    if not args.skip_historical:
        asyncio.run(
            run_historical_calibration(
                stations=args.stations,
                days=args.days,
                seed=args.seed,
            )
        )


if __name__ == "__main__":
    main()

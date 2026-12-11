"""Unit tests for parametric normal baseline, walk-forward CV, 5-min ASOS/SPECI, and daily feeds."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.data.daily_feeds import IEMNWSCLIClient, OpenMeteoMultiModelDailyClient
from src.data.features import DisagreementFeatureBuilder, LiveSensorReading
from src.data.feeds import SyntheticWeatherGenerator
from src.data.live_feeds import IEMFiveMinuteASOSClient, resolve_station
from src.execution.adapter import PaperExchangeAdapter
from src.execution.sniper import OpeningQuoteSniper
from src.models.base import DEFAULT_DELTAS
from src.models.benchmark_feed import GaussianBenchmarkAdapter
from src.models.daily import DailyTargetType
from src.models.parametric_normal import HeteroscedasticNormalModel
from src.models.persistence import load_station_bundle, save_station_bundle, train_station_bundle
from src.schemas import MarketRung, SniperConfig


def test_heteroscedastic_normal_model_and_walk_forward_station_bundle(tmp_path: Path) -> None:
    ds = SyntheticWeatherGenerator(station_id="KLAX", seed=33).generate(n_events=160)
    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(ds.snapshots)
    y = ds.realized_deltas

    param = HeteroscedasticNormalModel(
        deltas=DEFAULT_DELTAS,
        mean_xgb_params={"n_estimators": 20, "max_depth": 3},
        var_xgb_params={"n_estimators": 15, "max_depth": 2},
        oof_splits=3,
    ).fit(X[:120], y[:120])

    mu, sigma = param.predict_mean_std(X[120:])
    surv = param.predict_survival(X[120:])
    assert mu.shape == (40,)
    assert sigma.shape == (40,)
    assert np.all(sigma > 0.0)
    assert param.oof_nll_ is not None
    assert 0.5 <= param.sigma_scale_ <= 3.0
    assert np.all(np.diff(surv, axis=1) <= 1e-12)

    # Walk-forward CV bundle includes parametric component and round-trips cleanly
    bundle = train_station_bundle(
        station_id="KLAX",
        snapshots=ds.snapshots,
        realized_deltas=ds.realized_deltas,
        benchmark_means=ds.benchmark_means,
        benchmark_stds=ds.benchmark_stds,
        xgb_params={"n_estimators": 20, "max_depth": 3},
        mlp_epochs=12,
        mlp_patience=4,
        calibration_splits=3,
        walk_forward_splits=3,
        include_parametric=True,
    )
    assert bundle.parametric_model is not None
    assert bundle.metadata["walk_forward_splits"] == 3
    assert "parametric" in bundle.ensemble.weights

    save_station_bundle(bundle, tmp_path)
    loaded = load_station_bundle("KLAX", tmp_path)
    assert loaded.parametric_model is not None

    snap = ds.snapshots[-1]
    nbm = GaussianBenchmarkAdapter(mean=snap.baseline.target_value_forecast, std=1.5)
    d1, _, _, _ = bundle.predict_for_snapshot(snap, list(DEFAULT_DELTAS), nbm)
    d2, _, _, _ = loaded.predict_for_snapshot(snap, list(DEFAULT_DELTAS), nbm)
    np.testing.assert_allclose(d1.survival_probs, d2.survival_probs, atol=1e-7)


@pytest.mark.asyncio
async def test_five_min_asos_speci_ingestion_and_sniper_cache_invalidation() -> None:
    obs_t1 = datetime(2026, 8, 9, 14, 53, tzinfo=UTC)
    obs_t2 = datetime(2026, 8, 9, 15, 5, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "last_ob": {
                    "utc_valid": obs_t2.isoformat().replace("+00:00", "Z"),
                    "raw": "SPECI KLAX 091505Z 25014KT 10SM CLR 23/15 A2991 RMK AO2 T02280150",
                    "airtemp[F]": 73.04,
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        asos = IEMFiveMinuteASOSClient(client=client)
        speci_reading = await asos.fetch_latest("KLAX")

    assert speci_reading.station_id == "KLAX"
    assert speci_reading.observed_at == obs_t2
    # T0228 = 22.8 C = 73.04 F
    assert speci_reading.actual_value == pytest.approx(73.04, abs=0.02)

    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    rungs = [
        MarketRung(market_id="EV1-T72", event_id="EV1", threshold=72.0),
        MarketRung(market_id="EV1-T73", event_id="EV1", threshold=73.0),
    ]
    sniper = OpeningQuoteSniper(adapter=PaperExchangeAdapter(), config=SniperConfig())
    initial_dist = GaussianBenchmarkAdapter(mean=71.0, std=1.0).to_distribution(
        event_id="EV1", reference_value=71.0, deltas=[1.0, 2.0]
    )
    sniper.precache_forecast(
        event_id="EV1",
        rungs=rungs,
        open_time=open_t,
        distribution=initial_dist,
        observation_time=obs_t1,
        live_temp_f=71.0,
    )

    def _recompute(reading: LiveSensorReading):
        return GaussianBenchmarkAdapter(mean=reading.actual_value, std=1.0).to_distribution(
            event_id="EV1", reference_value=71.0, deltas=[1.0, 2.0]
        )

    # Older observation is ignored
    stale = speci_reading.model_copy(update={"observed_at": obs_t1})
    assert not await sniper.refresh_if_newer_observation("EV1", stale, _recompute)

    # Tiny temperature jitter below min_temp_delta_f is ignored
    tiny = speci_reading.model_copy(update={"actual_value": 71.1})
    assert not await sniper.refresh_if_newer_observation(
        "EV1", tiny, _recompute, min_temp_delta_f=0.3
    )

    # Real SPECI jump triggers atomic cache refresh
    refreshed = await sniper.refresh_if_newer_observation("EV1", speci_reading, _recompute)
    assert refreshed is True
    cached = sniper.get_cached_forecast("EV1")
    assert cached is not None
    assert cached.observation_time == obs_t2
    assert cached.live_temp_f == pytest.approx(73.04, abs=0.02)
    p73_old = initial_dist.prob_at_or_above(73.0)
    p73_new = cached.distribution.prob_at_or_above(73.0)
    assert p73_old is not None and p73_new is not None and p73_new > p73_old + 0.50

    assert sniper.invalidate_forecast("EV1") is True
    assert sniper.get_cached_forecast("EV1") is None


@pytest.mark.asyncio
async def test_iem_nws_cli_and_open_meteo_multi_model_daily_clients() -> None:
    target_d = date(2026, 8, 9)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "json/cli.py" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"valid": "2026-08-08", "high": 79, "low": 64},
                        {"valid": "2026-08-09", "high": 82, "low": 66},
                    ]
                },
            )
        if "open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "daily": {
                        "time": ["2026-08-08", "2026-08-09"],
                        "temperature_2m_max_ncep_hrrr_conus": [78.5, 81.5],
                        "temperature_2m_max_ncep_nbm_conus": [78.0, 80.5],
                        "temperature_2m_max_ecmwf_ifs025": [79.0, 82.0],
                        "temperature_2m_max_gfs_seamless": [77.5, 80.0],
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cli_records = await IEMNWSCLIClient(client=client).fetch_year("KLAX", 2026)
        daily_fcst = await OpenMeteoMultiModelDailyClient(client=client).fetch_daily_forecasts(
            "KLAX", target_date=target_d, target_type=DailyTargetType.DAILY_HIGH
        )

    assert len(cli_records) == 2
    assert cli_records[1].trade_date == target_d
    assert cli_records[1].high_f == 82.0
    assert cli_records[1].low_f == 66.0

    assert daily_fcst.hrrr_f == 81.5
    assert daily_fcst.nbm_f == 80.5
    assert daily_fcst.ecmwf_f == 82.0
    assert daily_fcst.gfs_f == 80.0
    assert daily_fcst.consensus_mean_f == pytest.approx(81.0)
    assert daily_fcst.model_spread_std_f > 0.5

    snap = OpenMeteoMultiModelDailyClient.to_daily_snapshot(
        event_id="KXHIGHLAX-26AUG09",
        station=resolve_station("KLAX"),
        forecast=daily_fcst,
        current_temp=77.0,
        observed_extreme_so_far=78.5,
        hours_remaining_in_day=7.0,
    )
    assert snap.baseline_daily_forecast == pytest.approx(81.0)
    assert snap.ecmwf_daily_forecast == 82.0
    assert snap.gfs_daily_forecast == 80.0
    assert snap.observed_extreme_so_far == 78.5

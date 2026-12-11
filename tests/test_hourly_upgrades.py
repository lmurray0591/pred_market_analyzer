"""Unit tests for bug fixes, richer meteorological features, OOF calibration, and persistence."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy.special import expit, logit

from src.data.features import (
    BaselineForecast,
    DisagreementFeatureBuilder,
    FeatureSnapshot,
    LiveSensorReading,
    solar_geometry,
    wind_speed_dir_to_uv,
)
from src.data.feeds import METARParser, SyntheticWeatherGenerator
from src.data.historical import (
    HistoricalDatasetBuilder,
    IEMHistoricalASOSClient,
    OpenMeteoHistoricalForecastClient,
)
from src.data.live_feeds import AviationWeatherMETARClient, OpenMeteoNOAAModelClient
from src.models.base import DEFAULT_DELTAS
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser
from src.models.ensemble import LogOddsEnsemble
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.models.persistence import (
    load_station_bundle,
    save_station_bundle,
    train_station_bundle,
)


def test_solar_geometry_fixes_utc_is_daytime_bug_for_us_stations() -> None:
    builder = DisagreementFeatureBuilder()
    base = BaselineForecast(current_value_forecast=75.0, target_value_forecast=76.0)
    live = LiveSensorReading(station_id="KLAX", actual_value=75.5)

    # 2026-08-09 01:00 UTC is 6:00 PM PDT in Los Angeles -> daytime (old UTC check gave 0.0!)
    lax_evening_utc = datetime(2026, 8, 9, 1, 0, tzinfo=UTC)
    snap_day = FeatureSnapshot(
        event_id="EV-DAY",
        station_id="KLAX",
        target_time=lax_evening_utc,
        baseline=base,
        live=live,
    )
    feat_day = builder.to_feature_dict(snap_day)
    assert feat_day["solar_elevation_deg"] > 10.0
    assert feat_day["is_daytime"] == 1.0

    # 2026-08-09 08:00 UTC is 1:00 AM PDT in Los Angeles -> nighttime (old UTC check gave 1.0!)
    lax_night_utc = datetime(2026, 8, 9, 8, 0, tzinfo=UTC)
    snap_night = FeatureSnapshot(
        event_id="EV-NIGHT",
        station_id="KLAX",
        target_time=lax_night_utc,
        baseline=base,
        live=live,
    )
    feat_night = builder.to_feature_dict(snap_night)
    assert feat_night["solar_elevation_deg"] < -20.0
    assert feat_night["is_daytime"] == 0.0

    # Explicit lat/lon override for unknown station (Tokyo at 03:00 UTC = noon JST)
    elev_tyo, _ = solar_geometry(datetime(2026, 8, 9, 3, 0, tzinfo=UTC), 35.68, 139.69)
    assert elev_tyo > 60.0
    snap_tyo = FeatureSnapshot(
        event_id="EV-TYO",
        station_id="RJTT",
        target_time=datetime(2026, 8, 9, 3, 0, tzinfo=UTC),
        latitude=35.68,
        longitude=139.69,
        baseline=base,
        live=LiveSensorReading(station_id="RJTT", actual_value=85.0),
    )
    assert builder.to_feature_dict(snap_tyo)["is_daytime"] == 1.0


def test_open_meteo_extracts_target_hour_hrrr_covariates_and_wind_uv_and_pressure() -> None:
    curr_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    targ_t = datetime(2026, 8, 9, 16, 0, tzinfo=UTC)
    payload = {
        "hourly": {
            "time": ["2026-08-09T15:00", "2026-08-09T16:00"],
            "temperature_2m_ncep_hrrr_conus": [70.0, 73.0],
            "cloud_cover_ncep_hrrr_conus": [80.0, 20.0],
            "dew_point_2m_ncep_hrrr_conus": [60.0, 61.0],
            "wind_speed_10m_ncep_hrrr_conus": [10.0, 14.0],
            "wind_direction_10m_ncep_hrrr_conus": [270.0, 180.0],
            "shortwave_radiation_ncep_hrrr_conus": [180.0, 540.0],
            "pressure_msl_ncep_hrrr_conus": [1014.0, 1012.5],
            "temperature_2m_ncep_nbm_conus": [70.5, 72.5],
        }
    }
    baseline, nbm_temp = OpenMeteoNOAAModelClient.parse_open_meteo_payload(
        payload, current_time=curr_t, target_time=targ_t
    )
    assert nbm_temp == pytest.approx(72.5)
    assert baseline.covariates["cloud_cover"] == pytest.approx(0.80)
    assert baseline.target_covariates["cloud_cover"] == pytest.approx(0.20)
    assert baseline.covariates["pressure_hpa"] == pytest.approx(1014.0)
    assert baseline.target_covariates["pressure_hpa"] == pytest.approx(1012.5)

    # 270 deg (west wind blowing east): u = +10, v = 0
    assert baseline.covariates["wind_u"] == pytest.approx(10.0, abs=1e-3)
    assert baseline.covariates["wind_v"] == pytest.approx(0.0, abs=1e-3)
    # 180 deg (south wind blowing north): u = 0, v = +14
    assert baseline.target_covariates["wind_u"] == pytest.approx(0.0, abs=1e-3)
    assert baseline.target_covariates["wind_v"] == pytest.approx(14.0, abs=1e-3)

    snap = FeatureSnapshot(
        event_id="EV-HRRR",
        station_id="KLAX",
        target_time=targ_t,
        baseline=baseline,
        live=LiveSensorReading(
            station_id="KLAX",
            actual_value=71.0,
            covariates={
                "cloud_cover": 0.50,
                "dewpoint": 59.0,
                "wind_speed": 10.0,
                "wind_u": 10.0,
                "wind_v": 0.0,
                "solar_flux": 0.5,
                "pressure_hpa": 1013.5,
                "pressure_tendency_3h": -1.8,
            },
        ),
    )
    feat = DisagreementFeatureBuilder().to_feature_dict(snap)
    assert feat["baseline_target_cloud_cover"] == pytest.approx(0.20)
    assert feat["baseline_delta_cloud_cover"] == pytest.approx(-0.60)
    assert feat["baseline_delta_pressure_hpa"] == pytest.approx(-1.5)
    assert feat["live_dewpoint_depression"] == pytest.approx(12.0)  # 71 - 59
    assert feat["baseline_dewpoint_depression"] == pytest.approx(10.0)  # 70 - 60
    assert feat["disagreement_dewpoint_depression"] == pytest.approx(2.0)
    assert feat["baseline_target_dewpoint_depression"] == pytest.approx(12.0)  # 73 - 61
    assert feat["pressure_tendency_3h"] == pytest.approx(-1.8)


def test_metar_parser_and_awc_client_extract_wind_uv_pressure_and_tendency() -> None:
    raw = "KLAX 091453Z 27010KT 10SM FEW015 21/16 A2992 RMK AO2 SLP134 T02110161 57018"
    reading = METARParser.parse_reading(raw, station_id="KLAX")
    u, v = wind_speed_dir_to_uv(10.0, 270.0)
    assert reading.covariates["wind_u"] == pytest.approx(u)
    assert reading.covariates["wind_v"] == pytest.approx(v)
    assert reading.covariates["pressure_hpa"] == pytest.approx(1013.4)
    # 57018 -> code 7 (falling), 1.8 hPa -> -1.8
    assert reading.covariates["pressure_tendency_3h"] == pytest.approx(-1.8)

    # AWC client computes 3h pressure tendency from historical records when RMK 5appp is absent
    t0 = datetime(2026, 8, 9, 12, 0, tzinfo=UTC)
    records = [
        {
            "obsTime": int(t0.timestamp()),
            "temp": 18.0,
            "dewp": 15.0,
            "wspd": 6,
            "wdir": 240,
            "altim": 1015.0,
        },
        {
            "obsTime": int((t0 + timedelta(hours=3)).timestamp()),
            "temp": 21.1,
            "dewp": 16.1,
            "wspd": 10,
            "wdir": 270,
            "altim": 1012.6,
            "rawOb": "KLAX 091453Z 27010KT 10SM FEW015 21/16 A2990 RMK AO2 T02110161",
        },
    ]
    awc_reading = AviationWeatherMETARClient.parse_awc_records(records, station_id="KLAX")
    assert awc_reading.covariates["pressure_tendency_3h"] == pytest.approx(-2.4, abs=0.1)


def test_ladder_mlp_early_stopping_lr_scheduler_and_state_roundtrip() -> None:
    gen = SyntheticWeatherGenerator(station_id="KLAX", seed=17)
    ds = gen.generate(n_events=180)
    X = DisagreementFeatureBuilder().transform_batch(ds.snapshots)
    y = ds.realized_deltas

    mlp = LadderMLPModel(
        deltas=DEFAULT_DELTAS,
        epochs=60,
        batch_size=32,
        val_fraction=0.20,
        patience=5,
        use_lr_scheduler=True,
        random_state=17,
    ).fit(X, y)

    assert mlp.best_val_loss_ is not None
    assert 1 <= mlp.best_epoch_ <= len(mlp.train_history_)
    assert all("val_loss" in rec for rec in mlp.train_history_)

    restored = LadderMLPModel.from_state_bundle(mlp.state_bundle())
    np.testing.assert_allclose(
        mlp.predict_survival(X[:15]),
        restored.predict_survival(X[:15]),
        atol=1e-7,
    )


def test_ladder_xgb_oof_temperature_calibration_reduces_overconfidence() -> None:
    rng = np.random.default_rng(12)
    n = 400
    deltas = (-2.0, -1.0, 0.0, 1.0, 2.0)
    true_mu = rng.normal(0.0, 1.0, size=n)
    y = true_mu + rng.normal(0.0, 1.0, size=n)

    # Deliberately overconfident OOF survival probabilities (logits scaled by 2.5x)
    true_surv = NBMStationBulletinParser.batch_survival_from_normal(
        means=true_mu, stds=np.ones(n), reference_values=np.zeros(n), deltas=deltas
    )
    overconfident = expit(logit(np.clip(true_surv, 1e-5, 1.0 - 1e-5)) * 2.5)

    model = LadderXGBModel(deltas=deltas)
    best_t = model.calibrate_temperature_from_oof(overconfident, y, objective="log_loss")
    assert best_t > 1.5
    assert model.temperature == pytest.approx(best_t)
    assert model.oof_calibration_loss_ is not None

    # Full OOF calibration via CV on synthetic data
    ds = SyntheticWeatherGenerator(station_id="KLAX", seed=7).generate(n_events=120)
    X = DisagreementFeatureBuilder().transform_batch(ds.snapshots)
    xgb_cal = LadderXGBModel(
        deltas=DEFAULT_DELTAS, xgb_params={"n_estimators": 20, "max_depth": 3}
    ).fit(X, ds.realized_deltas, calibrate_temperature=True, calibration_splits=3)
    assert 0.25 <= xgb_cal.temperature <= 4.0
    assert xgb_cal.oof_calibration_loss_ is not None


def test_log_odds_ensemble_regime_conditional_weights() -> None:
    rng = np.random.default_rng(55)
    n = 300
    deltas = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    regimes = np.array(["day"] * (n // 2) + ["night"] * (n // 2))
    true_mu = rng.normal(0.0, 1.0, size=n)
    y = np.clip(np.round(true_mu + rng.normal(0.0, 0.7, size=n)), -3.0, 3.0)

    # Model A is accurate during the day and noisy at night; Model B is the opposite
    mu_a = np.where(regimes == "day", true_mu, true_mu + rng.normal(2.0, 1.5, size=n))
    mu_b = np.where(regimes == "night", true_mu, true_mu + rng.normal(-2.0, 1.5, size=n))

    surv_a = NBMStationBulletinParser.batch_survival_from_normal(
        means=mu_a, stds=np.full(n, 0.8), reference_values=np.zeros(n), deltas=deltas
    )
    surv_b = NBMStationBulletinParser.batch_survival_from_normal(
        means=mu_b, stds=np.full(n, 0.8), reference_values=np.zeros(n), deltas=deltas
    )

    ens = LogOddsEnsemble.fit_weights(
        {"model_a": surv_a, "model_b": surv_b},
        deltas=deltas,
        realized_deltas=y,
        objective="crps",
        regimes=regimes,
        min_regime_samples=20,
    )
    assert "day" in ens.regime_weights and "night" in ens.regime_weights
    assert ens.regime_weights["day"]["model_a"] > ens.regime_weights["day"]["model_b"]
    assert ens.regime_weights["night"]["model_b"] > ens.regime_weights["night"]["model_a"]

    blended_surv, blended_pmf = ens.blend_survival_arrays(
        {"model_a": surv_a, "model_b": surv_b}, regimes=regimes
    )
    assert blended_surv.shape == (n, len(deltas))
    np.testing.assert_allclose(np.sum(blended_pmf, axis=1), 1.0, atol=1e-12)


@pytest.mark.asyncio
async def test_historical_loader_and_station_bundle_persistence_and_unrounded_strikes(
    tmp_path: Path,
) -> None:
    asos_csv = "\n".join(
        [
            "station,valid,tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,metar",
            "LAX,2026-08-09 13:53,68.0,59.0,250,6,29.96,1014.5,BKN,M,M,M",
            "LAX,2026-08-09 14:53,69.98,60.98,270,10,29.92,1013.2,FEW,M,M,"
            "KLAX 091453Z 27010KT 10SM FEW015 21/16 A2992 RMK AO2 SLP132 T02110161",
            "LAX,2026-08-09 15:53,72.0,61.0,260,12,29.90,1012.5,CLR,M,M,M",
        ]
    )
    om_payload = {
        "hourly": {
            "time": ["2026-08-09T14:00", "2026-08-09T15:00", "2026-08-09T16:00"],
            "temperature_2m_ncep_hrrr_conus": [68.5, 70.5, 72.5],
            "cloud_cover_ncep_hrrr_conus": [75.0, 50.0, 10.0],
            "dew_point_2m_ncep_hrrr_conus": [59.0, 60.0, 60.5],
            "wind_speed_10m_ncep_hrrr_conus": [6.0, 9.0, 11.0],
            "wind_direction_10m_ncep_hrrr_conus": [250.0, 270.0, 260.0],
            "shortwave_radiation_ncep_hrrr_conus": [100.0, 280.0, 520.0],
            "pressure_msl_ncep_hrrr_conus": [1014.5, 1013.2, 1012.5],
            "temperature_2m_ncep_nbm_conus": [68.0, 70.0, 72.0],
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "mesonet.agron.iastate.edu" in str(request.url):
            return httpx.Response(200, text=asos_csv)
        if "historical-forecast-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=om_payload)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hist_builder = HistoricalDatasetBuilder(
            asos_client=IEMHistoricalASOSClient(client=client),
            forecast_client=OpenMeteoHistoricalForecastClient(client=client),
        )
        ds = await hist_builder.build("KLAX", date(2026, 8, 9), date(2026, 8, 9))

    assert ds.station_id == "KLAX"
    assert len(ds.snapshots) == 2
    # Second event: live=69.98 (15:00 UTC) -> settled=72.0 (16:00 UTC), delta=+2.02
    assert ds.snapshots[1].live.actual_value == pytest.approx(69.98, abs=0.02)
    assert ds.realized_deltas[1] == pytest.approx(2.02, abs=0.02)
    assert ds.snapshots[1].baseline.target_covariates["cloud_cover"] == pytest.approx(0.10)

    # Train, save, reload StationModelBundle and test exact unrounded strike mapping
    synth = SyntheticWeatherGenerator(station_id="KLAX", seed=42).generate(n_events=120)
    bundle = train_station_bundle(
        station_id="KLAX",
        snapshots=synth.snapshots,
        realized_deltas=synth.realized_deltas,
        benchmark_means=synth.benchmark_means,
        benchmark_stds=synth.benchmark_stds,
        xgb_params={"n_estimators": 20, "max_depth": 3},
        mlp_epochs=15,
        mlp_patience=4,
        calibration_splits=3,
    )
    save_station_bundle(bundle, tmp_path)
    loaded = load_station_bundle("KLAX", tmp_path)

    # Live snapshot with fractional T-group temperature (62.96°F) mapped to integer strikes
    live_snap = ds.snapshots[1].model_copy(
        update={
            "live": ds.snapshots[1].live.model_copy(update={"actual_value": 62.96}),
        }
    )
    strikes = [62.0, 63.0, 64.0, 65.0]
    live_deltas = [float(s - 62.96) for s in strikes]
    nbm = GaussianBenchmarkAdapter(mean=64.0, std=1.5)

    blended_orig, _, _, _ = bundle.predict_for_snapshot(live_snap, live_deltas, nbm)
    blended_loaded, _, _, _ = loaded.predict_for_snapshot(live_snap, live_deltas, nbm)

    # Reference value is preserved unrounded and every integer strike resolves cleanly
    assert blended_loaded.reference_value == pytest.approx(62.96)
    for strike in strikes:
        p = blended_loaded.prob_at_or_above(strike)
        assert p is not None and 0.0 <= p <= 1.0
    np.testing.assert_allclose(
        blended_orig.survival_probs,
        blended_loaded.survival_probs,
        atol=1e-7,
    )

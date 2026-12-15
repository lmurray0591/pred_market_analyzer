"""Unit tests for Kalshi Weather Index baskets, Kalshi settlement grading, and live-snipe guards."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.cli import _build_parser, resolve_cli_runtime_settings
from src.data.features import BaselineForecast, FeatureSnapshot, LiveSensorReading
from src.data.historical import (
    HistoricalDatasetBuilder,
    IEMHistoricalASOSClient,
    OpenMeteoHistoricalForecastClient,
)
from src.data.live_feeds import (
    DEFAULT_STATIONS,
    AviationWeatherMETARClient,
    IEMFiveMinuteASOSClient,
    IEMNBMBulletinClient,
    OpenMeteoNOAAModelClient,
    PublicNOAAWeatherFeed,
)
from src.data.quality import validate_feature_snapshot
from src.data.shadow_eval import (
    evaluate_shadow_log_file,
    evaluate_shadow_records,
    fetch_kalshi_settled_outcomes,
)
from src.execution.adapter import PaperExchangeAdapter
from src.execution.edge import EdgeCalculator, FlatFeeModel
from src.execution.risk import RiskManager
from src.execution.sniper import OpeningQuoteSniper
from src.models.base import survival_to_pmf
from src.schemas import (
    EdgeSignal,
    ForecastDistribution,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderSide,
    RiskLimits,
    SniperConfig,
)


def test_default_stations_define_kalshi_weather_index_baskets() -> None:
    assert DEFAULT_STATIONS["KNYC"].index_member_stations == (
        "KLGA",
        "KEWR",
        "KTEB",
        "KCDW",
        "KHPN",
        "KFRG",
        "KSMQ",
        "KISP",
    )
    assert DEFAULT_STATIONS["KLAX"].index_member_stations == (
        "KHHR",
        "KLAX",
        "KSMO",
        "KLGB",
        "KSNA",
    )
    assert DEFAULT_STATIONS["KMIA"].index_member_stations == (
        "KMIA",
        "KOPF",
        "KFLL",
        "KFXE",
        "KPMP",
    )
    assert DEFAULT_STATIONS["KORD"].index_member_stations == (
        "KMDW",
        "KORD",
        "KPWK",
        "KDPA",
        "KARR",
    )


@pytest.mark.asyncio
async def test_awc_and_iem_basket_single_request_averaging_and_quorum() -> None:
    obs_t = datetime(2026, 11, 30, 16, 53, tzinfo=UTC)
    obs_prev = obs_t - timedelta(hours=1)
    members = DEFAULT_STATIONS["KLAX"].index_member_stations  # 5 stations -> min 4

    awc_calls = 0

    def awc_handler(request: httpx.Request) -> httpx.Response:
        nonlocal awc_calls
        awc_calls += 1
        assert request.url.params.get("ids") == ",".join(members)
        # Return 4 of 5 stations (80% quorum met): 15C..18C -> 59F..64.4F (mean 61.7F)
        # Prior hour temps: 14C..17C -> 57.2F..62.6F (mean 59.9F)
        temps_c = {"KHHR": 15.0, "KLAX": 16.0, "KSMO": 17.0, "KLGB": 18.0}
        records = []
        for st, t_c in temps_c.items():
            records.append(
                {
                    "icaoId": st,
                    "obsTime": int(obs_prev.timestamp()),
                    "temp": t_c - 1.0,
                    "dewp": 10.0,
                    "wspd": 6.0,
                }
            )
            records.append(
                {
                    "icaoId": st,
                    "obsTime": int(obs_t.timestamp()),
                    "temp": t_c,
                    "dewp": 10.0,
                    "wspd": 8.0,
                }
            )
        return httpx.Response(200, json=records)

    async with httpx.AsyncClient(transport=httpx.MockTransport(awc_handler)) as client:
        awc = AviationWeatherMETARClient(client=client)
        composite = await awc.fetch_basket_latest(members, composite_station_id="KLAX")

    assert awc_calls == 1
    assert composite.station_id == "KLAX"
    assert composite.actual_value == pytest.approx(61.7, abs=0.02)
    assert composite.recent_values == [pytest.approx(59.9, abs=0.02)]
    assert composite.covariates["wind_speed"] == pytest.approx(8.0)

    # Quorum failure: only 3 of 5 stations reporting (< 80%)
    def awc_low_quorum(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"icaoId": st, "obsTime": int(obs_t.timestamp()), "temp": 16.0}
                for st in ("KHHR", "KLAX", "KSMO")
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(awc_low_quorum)) as client:
        awc = AviationWeatherMETARClient(client=client)
        with pytest.raises(ValueError, match="quorum"):
            await awc.fetch_basket_latest(members, composite_station_id="KLAX")

    # IEM 5-minute basket: single request with repeated ?station= params & freshest preference
    iem_calls = 0
    fresh_t = datetime(2026, 11, 30, 16, 58, tzinfo=UTC)

    def iem_handler(request: httpx.Request) -> httpx.Response:
        nonlocal iem_calls
        iem_calls += 1
        assert request.url.params.get_list("station") == ["HHR", "LAX", "SMO", "LGB", "SNA"]
        return httpx.Response(
            200,
            json={
                "data": [
                    # Older reading for LAX should be overridden by fresher 16:58 reading
                    {
                        "station": "LAX",
                        "utc_valid": obs_t.isoformat().replace("+00:00", "Z"),
                        "airtemp[F]": 60.0,
                    },
                    {
                        "station": "LAX",
                        "utc_valid": fresh_t.isoformat().replace("+00:00", "Z"),
                        "airtemp[F]": 64.0,
                    },
                    {
                        "station": "HHR",
                        "utc_valid": fresh_t.isoformat().replace("+00:00", "Z"),
                        "airtemp[F]": 62.0,
                    },
                    {
                        "station": "SMO",
                        "utc_valid": fresh_t.isoformat().replace("+00:00", "Z"),
                        "airtemp[F]": 66.0,
                    },
                    {
                        "station": "LGB",
                        "utc_valid": fresh_t.isoformat().replace("+00:00", "Z"),
                        "airtemp[F]": 68.0,
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(iem_handler)) as client:
        iem = IEMFiveMinuteASOSClient(client=client)
        iem_comp = await iem.fetch_basket_latest(members, composite_station_id="KLAX")

    assert iem_calls == 1
    assert iem_comp.observed_at == fresh_t
    assert iem_comp.actual_value == pytest.approx(65.0, abs=0.01)


@pytest.mark.asyncio
async def test_public_weather_feed_prefers_fresher_iem_basket_and_preserves_awc_lags() -> None:
    target_t = datetime(2026, 11, 30, 18, 0, tzinfo=UTC)
    awc_t = datetime(2026, 11, 30, 16, 53, tzinfo=UTC)
    awc_prev = awc_t - timedelta(hours=1)
    iem_t = datetime(2026, 11, 30, 16, 58, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "json/current.py" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "station": short,
                            "utc_valid": iem_t.isoformat().replace("+00:00", "Z"),
                            "airtemp[F]": temp_f,
                        }
                        for short, temp_f in [
                            ("HHR", 64.0),
                            ("LAX", 65.0),
                            ("SMO", 66.0),
                            ("LGB", 67.0),
                            ("SNA", 68.0),
                        ]
                    ]
                },
            )
        if "aviationweather.gov" in url:
            recs = []
            for st in ("KHHR", "KLAX", "KSMO", "KLGB", "KSNA"):
                recs.append({"icaoId": st, "obsTime": int(awc_prev.timestamp()), "temp": 15.0})
                recs.append({"icaoId": st, "obsTime": int(awc_t.timestamp()), "temp": 16.0})
            return httpx.Response(200, json=recs)
        if "open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-11-30T17:00", "2026-11-30T18:00"],
                        "temperature_2m_ncep_hrrr_conus": [65.0, 67.0],
                        "temperature_2m_ncep_nbm_conus": [65.5, 67.5],
                    }
                },
            )
        if "mos.json" in url:
            return httpx.Response(
                200,
                json={"data": [{"ftime_utc": "2026-11-30T18:00:00.000", "tmp": 67, "tsd": 1.3}]},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        feed = PublicNOAAWeatherFeed(
            metar_client=AviationWeatherMETARClient(client=client),
            open_meteo_client=OpenMeteoNOAAModelClient(client=client),
            iem_nbm_client=IEMNBMBulletinClient(client=client),
            iem_asos_client=IEMFiveMinuteASOSClient(client=client),
        )
        snap, _ = await feed.fetch_snapshot_and_benchmark(
            station_id="KLAX",
            event_id="KXTEMPLAXHS-26NOV3018",
            target_time=target_t,
            current_time=target_t - timedelta(hours=1),
        )

    # Fresh IEM 5-min basket mean = (64+65+66+67+68)/5 = 66.0°F, with AWC lag preserved (15C = 59F)
    assert snap.live.observed_at == iem_t
    assert snap.live.actual_value == pytest.approx(66.0, abs=0.01)
    assert snap.live.recent_values == [pytest.approx(59.0, abs=0.05)]


@pytest.mark.asyncio
async def test_historical_builder_composites_basket_and_enforces_quorum() -> None:
    # For KLAX (5 stations):
    # - 14:00 UTC: all 5 stations report (temps 68, 69, 70, 71, 72 -> mean 70.0)
    # - 15:00 UTC: 4 of 5 stations report (70, 71, 72, 73 -> mean 71.5) -> passes 80% quorum!
    # - 16:00 UTC: only 3 of 5 stations report -> FAILS 80% quorum and is dropped!
    station_rows = {
        "HHR": [
            "HHR,2026-08-09 13:53,68.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "HHR,2026-08-09 14:53,70.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "HHR,2026-08-09 15:53,74.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
        ],
        "LAX": [
            "LAX,2026-08-09 13:53,69.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "LAX,2026-08-09 14:53,71.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "LAX,2026-08-09 15:53,75.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
        ],
        "SMO": [
            "SMO,2026-08-09 13:53,70.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "SMO,2026-08-09 14:53,72.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "SMO,2026-08-09 15:53,76.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
        ],
        "LGB": [
            "LGB,2026-08-09 13:53,71.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
            "LGB,2026-08-09 14:53,73.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
        ],
        "SNA": [
            "SNA,2026-08-09 13:53,72.0,55.0,250,6,29.92,1013.2,CLR,M,M,M",
        ],
    }
    header = "station,valid,tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,metar"
    om_payload = {
        "hourly": {
            "time": ["2026-08-09T14:00", "2026-08-09T15:00", "2026-08-09T16:00"],
            "temperature_2m_ncep_hrrr_conus": [70.0, 71.5, 75.0],
            "temperature_2m_ncep_nbm_conus": [70.0, 71.5, 75.0],
        }
    }
    fetched_stations: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "mesonet.agron.iastate.edu" in str(request.url):
            st = request.url.params.get("station", "")
            fetched_stations.append(st)
            csv_text = "\n".join([header, *station_rows[st]])
            return httpx.Response(200, text=csv_text)
        if "historical-forecast-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=om_payload)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        builder = HistoricalDatasetBuilder(
            asos_client=IEMHistoricalASOSClient(client=client),
            forecast_client=OpenMeteoHistoricalForecastClient(client=client),
            station_pace_seconds=0.0,
        )
        ds = await builder.build("KLAX", date(2026, 8, 9), date(2026, 8, 9))

    assert fetched_stations == ["HHR", "LAX", "SMO", "LGB", "SNA"]
    # Only the 14:00 -> 15:00 pair survives (16:00 dropped due to 3/5 < 4/5 quorum)
    assert len(ds.snapshots) == 1
    assert ds.snapshots[0].live.actual_value == pytest.approx(70.0)
    assert ds.realized_values[0] == pytest.approx(71.5)
    assert ds.realized_deltas[0] == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_shadow_eval_prefers_kalshi_official_result_and_expiration_value(
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    rec = {
        "event_id": "KXTEMPNYCHS-26AUG0915",
        "station_id": "KNYC",
        "target_time": t1.isoformat(),
        "rungs": [
            {
                "market_id": "KXTEMPNYCHS-26AUG0915-T72",
                "threshold": 72.0,
                "contract_type": "at_or_above",
                "midpoint": 0.45,
                "model_prob": 0.85,
                "signal_side": "buy_yes",
                "signal_price": 0.47,
            }
        ],
    }

    # Single-station IEM ASOS says 70.0°F (which would grade T72 as NO / loss),
    # whereas Kalshi official Weather Index settled at expiration_value=73.4°F / result="yes"!
    asos_obs = {
        "KNYC": {
            t1: LiveSensorReading(
                station_id="KNYC",
                observed_at=t1 - timedelta(minutes=7),
                actual_value=70.0,
            )
        }
    }

    # 1. Direct kalshi_results_by_market overrides single-station ASOS
    report_by_result = evaluate_shadow_records(
        records=[rec],
        obs_by_station_hour=asos_obs,
        contracts_per_signal=10,
        now=t1 + timedelta(hours=1),
        kalshi_results_by_market={"KXTEMPNYCHS-26AUG0915-T72": True},
    )
    assert report_by_result.settled_events == 1
    assert report_by_result.win_rate == pytest.approx(1.0)
    assert report_by_result.net_pnl_usd > 0.0

    # 2. kalshi_values_by_event overrides single-station ASOS when per-market result absent
    report_by_exp = evaluate_shadow_records(
        records=[rec],
        obs_by_station_hour=asos_obs,
        contracts_per_signal=10,
        now=t1 + timedelta(hours=1),
        kalshi_values_by_event={"KXTEMPNYCHS-26AUG0915": 73.4},
    )
    assert report_by_exp.settled_events == 1
    assert report_by_exp.win_rate == pytest.approx(1.0)
    assert report_by_exp.net_pnl_usd > 0.0

    # 3. End-to-end fetch_kalshi_settled_outcomes + evaluate_shadow_log_file
    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/markets"):
            assert request.url.params.get("event_ticker") == "KXTEMPNYCHS-26AUG0915"
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "ticker": "KXTEMPNYCHS-26AUG0915-T72",
                            "event_ticker": "KXTEMPNYCHS-26AUG0915",
                            "result": "yes",
                            "expiration_value": "73.4",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    log_file = tmp_path / "shadow_kalshi.jsonl"
    log_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    async with httpx.AsyncClient(transport=httpx.MockTransport(kalshi_handler)) as k_client:
        results_map, values_map = await fetch_kalshi_settled_outcomes(
            ["KXTEMPNYCHS-26AUG0915"], client=k_client
        )
        assert results_map == {"KXTEMPNYCHS-26AUG0915-T72": True}
        assert values_map == {"KXTEMPNYCHS-26AUG0915": pytest.approx(73.4)}

        report_file = await evaluate_shadow_log_file(
            log_path=log_file,
            contracts_per_signal=10,
            kalshi_client=k_client,
        )
    assert report_file.settled_events == 1
    assert report_file.win_rate == pytest.approx(1.0)
    assert report_file.net_pnl_usd > 0.0


def test_require_two_sided_book_rejects_one_sided_stubs() -> None:
    one_sided_ask_only = OrderbookSnapshot(
        market_id="EV1-T70",
        event_id="EV1",
        threshold=70.0,
        bids=[],
        asks=[OrderbookLevel(price=0.40, size=50)],
    )
    two_sided = OrderbookSnapshot(
        market_id="EV1-T70",
        event_id="EV1",
        threshold=70.0,
        bids=[OrderbookLevel(price=0.35, size=50)],
        asks=[OrderbookLevel(price=0.40, size=50)],
    )

    calc_strict = EdgeCalculator(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(min_net_edge=0.10, require_two_sided_book=True),
    )
    assert calc_strict.evaluate_rung(one_sided_ask_only, model_prob=0.80) is None
    sig = calc_strict.evaluate_rung(two_sided, model_prob=0.80)
    assert sig is not None and sig.side == OrderSide.BUY_YES

    # Default require_two_sided_book=False preserves backward compatibility
    calc_default = EdgeCalculator(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(min_net_edge=0.10),
    )
    assert calc_default.evaluate_rung(one_sided_ask_only, model_prob=0.80) is not None


@pytest.mark.asyncio
async def test_max_rungs_per_event_kelly_ranking_and_state_persistence(tmp_path: Path) -> None:
    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    now_t = open_t + timedelta(seconds=5)
    event_id = "KXTEMPLAXHS-26AUG0915"
    # threshold 70 -> model=0.81, ask=0.65, fee=0.01 => net_edge=0.15, Kelly=0.15/(1-0.66)=0.441
    # threshold 71 -> model=0.52, ask=0.35, fee=0.01 => net_edge=0.16, Kelly=0.16/(1-0.36)=0.250
    rungs = [
        MarketRung(market_id="M-HIGH-KELLY", event_id=event_id, threshold=70.0, open_time=open_t),
        MarketRung(market_id="M-LOW-KELLY", event_id=event_id, threshold=71.0, open_time=open_t),
    ]
    surv = np.array([0.81, 0.52])
    dist = ForecastDistribution(
        event_id=event_id,
        source="test",
        reference_value=70.0,
        deltas=[0.0, 1.0],
        survival_probs=surv.tolist(),
        pmf_probs=survival_to_pmf(surv).tolist(),
    )

    state_file = tmp_path / "risk_state.json"
    limits = RiskLimits(
        max_lots_per_trade=20,
        max_lots_per_rung=40,
        max_lots_per_event=100,
        min_net_edge=0.10,
        max_rungs_per_event=1,
        require_two_sided_book=True,
    )
    adapter = PaperExchangeAdapter(fee_model=FlatFeeModel(0.01), rungs=rungs)
    risk_mgr = RiskManager(limits=limits, state_path=state_file)
    sniper = OpeningQuoteSniper(
        adapter=adapter,
        config=SniperConfig(risk_limits=limits),
        risk_manager=risk_mgr,
        clock=lambda: now_t,
    )
    sniper.precache_forecast(event_id=event_id, rungs=rungs, open_time=open_t, distribution=dist)

    snap_high_kelly = OrderbookSnapshot(
        market_id="M-HIGH-KELLY",
        event_id=event_id,
        threshold=70.0,
        timestamp=now_t,
        bids=[OrderbookLevel(price=0.62, size=50)],
        asks=[OrderbookLevel(price=0.65, size=50)],
    )
    snap_low_kelly = OrderbookSnapshot(
        market_id="M-LOW-KELLY",
        event_id=event_id,
        threshold=71.0,
        timestamp=now_t,
        bids=[OrderbookLevel(price=0.32, size=50)],
        asks=[OrderbookLevel(price=0.35, size=50)],
    )
    await adapter.publish_snapshot(snap_high_kelly)
    await adapter.publish_snapshot(snap_low_kelly)

    # Pass lower-Kelly (higher raw net_edge) first to confirm Kelly sorting picks M-HIGH-KELLY
    decisions = await sniper.on_orderbook_batch([snap_low_kelly, snap_high_kelly])
    fills = [d.fill for d in decisions if d.fill is not None]
    assert len(fills) == 1
    assert fills[0].market_id == "M-HIGH-KELLY"
    rejected = [d for d in decisions if d.market_id == "M-LOW-KELLY"]
    assert len(rejected) == 1
    assert "Per-event distinct rung cap reached (1)" in (rejected[0].reason or "")

    # Restart RiskManager from persisted state_file and verify rung cap persists across restarts
    restarted_rm = RiskManager(limits=limits, state_path=state_file)
    assert restarted_rm.event_distinct_rungs(event_id) == {"M-HIGH-KELLY"}

    sig_other = EdgeSignal(
        event_id=event_id,
        market_id="M-LOW-KELLY",
        threshold=71.0,
        side=OrderSide.BUY_YES,
        model_prob=0.52,
        executable_price=0.35,
        fee_per_contract=0.01,
        gross_edge=0.17,
        net_edge=0.16,
        available_size=50,
        timestamp=now_t,
    )
    res_other = restarted_rm.check_and_size(sig_other, market_open_time=open_t, now=now_t)
    assert not res_other.approved
    assert "Per-event distinct rung cap reached (1)" in (res_other.reason or "")

    # Adding to the already-traded rung is still allowed within max_lots_per_rung
    sig_same = sig_other.model_copy(
        update={
            "market_id": "M-HIGH-KELLY",
            "threshold": 70.0,
            "model_prob": 0.81,
            "executable_price": 0.65,
            "gross_edge": 0.16,
            "net_edge": 0.15,
        }
    )
    res_same = restarted_rm.check_and_size(sig_same, market_open_time=open_t, now=now_t)
    assert res_same.approved and res_same.approved_quantity == 20


def test_live_snipe_tight_cli_defaults_and_fresh_observation_gate() -> None:
    parser = _build_parser()

    snipe_args = parser.parse_args(["live-snipe"])
    snipe_limits, snipe_max_obs_age = resolve_cli_runtime_settings(snipe_args)
    assert snipe_limits.snipe_window_seconds == pytest.approx(180.0)
    assert snipe_limits.min_executable_price == pytest.approx(0.25)
    assert snipe_limits.max_executable_price == pytest.approx(0.75)
    assert snipe_limits.max_rungs_per_event == 1
    assert snipe_limits.require_two_sided_book is True
    assert snipe_max_obs_age == pytest.approx(15.0)

    dry_args = parser.parse_args(["live-dry-run"])
    dry_limits, dry_max_obs_age = resolve_cli_runtime_settings(dry_args)
    assert dry_limits.snipe_window_seconds == pytest.approx(3600.0)
    assert dry_limits.min_executable_price == pytest.approx(0.02)
    assert dry_limits.max_executable_price == pytest.approx(0.98)
    assert dry_limits.max_rungs_per_event is None
    assert dry_limits.require_two_sided_book is False
    assert dry_max_obs_age == pytest.approx(75.0)

    override_args = parser.parse_args(
        [
            "live-snipe",
            "--snipe-window",
            "90",
            "--max-rungs-per-event",
            "2",
            "--min-price",
            "0.20",
            "--max-price",
            "0.80",
            "--no-require-two-sided",
            "--max-obs-age-minutes",
            "10",
        ]
    )
    ov_limits, ov_obs_age = resolve_cli_runtime_settings(override_args)
    assert ov_limits.snipe_window_seconds == pytest.approx(90.0)
    assert ov_limits.max_rungs_per_event == 2
    assert ov_limits.min_executable_price == pytest.approx(0.20)
    assert ov_limits.max_executable_price == pytest.approx(0.80)
    assert ov_limits.require_two_sided_book is False
    assert ov_obs_age == pytest.approx(10.0)

    # Fresh-observation gate enforces 15-minute threshold when passed to validate_feature_snapshot
    now_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    base = BaselineForecast(
        source="noaa_hrrr",
        issued_at=now_t - timedelta(minutes=10),
        current_value_forecast=70.0,
        target_value_forecast=71.0,
    )
    stale_snap = FeatureSnapshot(
        event_id="EV1",
        station_id="KLAX",
        target_time=now_t + timedelta(hours=1),
        latitude=33.94,
        longitude=-118.41,
        baseline=base,
        live=LiveSensorReading(
            station_id="KLAX",
            observed_at=now_t - timedelta(minutes=20),
            actual_value=70.2,
        ),
    )
    fresh_snap = stale_snap.model_copy(
        update={
            "live": stale_snap.live.model_copy(update={"observed_at": now_t - timedelta(minutes=8)})
        }
    )
    res_stale = validate_feature_snapshot(stale_snap, now=now_t, max_observation_age_minutes=15.0)
    assert not res_stale.passed
    assert any("Stale METAR" in issue for issue in res_stale.issues)

    res_fresh = validate_feature_snapshot(fresh_snap, now=now_t, max_observation_age_minutes=15.0)
    assert res_fresh.passed


@pytest.mark.asyncio
async def test_unsettled_kalshi_event_stays_pending_without_asos_fallback(
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    rec = {
        "event_id": "KXTEMPNYCHS-26AUG0915",
        "station_id": "KNYC",
        "target_time": t1.isoformat(),
        "rungs": [
            {
                "market_id": "KXTEMPNYCHS-26AUG0915-T72",
                "threshold": 72.0,
                "contract_type": "at_or_above",
                "midpoint": 0.45,
                "model_prob": 0.85,
                "signal_side": "buy_yes",
                "signal_price": 0.47,
            }
        ],
    }
    log_file = tmp_path / "shadow_unsettled.jsonl"
    log_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    asos_called = False

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "markets": [
                    {
                        "ticker": "KXTEMPNYCHS-26AUG0915-T72",
                        "event_ticker": "KXTEMPNYCHS-26AUG0915",
                        "status": "closed",
                        "result": "",
                        "expiration_value": "",
                    }
                ]
            },
        )

    def asos_handler(request: httpx.Request) -> httpx.Response:
        nonlocal asos_called
        asos_called = True
        return httpx.Response(
            200,
            text=(
                "station,valid,tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,metar\n"
                "NYC,2026-08-09 14:53,75.0,60.0,250,8,29.92,1013.2,CLR,M,M,M\n"
            ),
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(kalshi_handler)) as k_client,
        httpx.AsyncClient(transport=httpx.MockTransport(asos_handler)) as a_client,
    ):
        report = await evaluate_shadow_log_file(
            log_path=log_file,
            contracts_per_signal=10,
            asos_client=IEMHistoricalASOSClient(client=a_client),
            kalshi_client=k_client,
        )

    assert report.pending_events == 1
    assert report.settled_events == 0
    assert report.signals_evaluated == 0
    assert not asos_called


def test_release_and_zero_fill_settle_free_max_rungs_per_event_slot() -> None:
    from src.schemas import OrderFill, OrderRequest, OrderStatus

    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    now_t = open_t + timedelta(seconds=5)
    limits = RiskLimits(max_rungs_per_event=1, min_net_edge=0.10)
    rm = RiskManager(limits=limits)

    sig_a = EdgeSignal(
        event_id="EV-SLOT",
        market_id="M-A",
        threshold=70.0,
        side=OrderSide.BUY_YES,
        model_prob=0.75,
        executable_price=0.50,
        fee_per_contract=0.01,
        gross_edge=0.25,
        net_edge=0.24,
        available_size=20,
        timestamp=now_t,
    )
    sig_b = sig_a.model_copy(update={"market_id": "M-B", "threshold": 71.0})

    # Reserve M-A -> M-B is blocked by max_rungs_per_event=1
    ord_a = OrderRequest(
        client_order_id="cid-a",
        event_id="EV-SLOT",
        market_id="M-A",
        threshold=70.0,
        side=OrderSide.BUY_YES,
        limit_price=0.50,
        quantity=10,
        expected_net_edge=0.24,
        model_prob=0.75,
        timestamp=now_t,
    )
    rm.reserve_order(ord_a, fee_per_contract=0.01)
    assert not rm.check_and_size(sig_b, market_open_time=open_t, now=now_t).approved

    # Releasing reservation frees the slot so M-B is now approved
    rm.release_reservation("cid-a")
    assert rm.event_distinct_rungs("EV-SLOT") == set()
    assert rm.check_and_size(sig_b, market_open_time=open_t, now=now_t).approved

    # Reserve M-A again and settle with 0 filled_quantity (unfilled IOC) -> frees slot
    rm.reserve_order(ord_a, fee_per_contract=0.01)
    assert not rm.check_and_size(sig_b, market_open_time=open_t, now=now_t).approved
    zero_fill = OrderFill(
        order_id="ord-0",
        client_order_id="cid-a",
        event_id="EV-SLOT",
        market_id="M-A",
        threshold=70.0,
        side=OrderSide.BUY_YES,
        status=OrderStatus.CANCELLED,
        filled_quantity=0,
        average_price=0.50,
        fee_usd=0.0,
    )
    rm.settle_reservation("cid-a", zero_fill)
    assert rm.event_distinct_rungs("EV-SLOT") == set()
    assert rm.check_and_size(sig_b, market_open_time=open_t, now=now_t).approved


"""Offline unit tests for public NOAA weather loaders and live public Kalshi REST adapter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pytest

from src.data.live_feeds import (
    AviationWeatherMETARClient,
    IEMNBMBulletinClient,
    OpenMeteoNOAAModelClient,
    PublicNOAAWeatherFeed,
    resolve_station,
)
from src.execution.adapter import KalshiAdapter
from src.execution.sniper import OpeningQuoteSniper
from src.models.base import survival_to_pmf
from src.schemas import (
    ExchangeName,
    ForecastDistribution,
    OrderSide,
    OrderStatus,
    RiskLimits,
    SniperConfig,
    TradingMode,
)


def _mock_kalshi_transport() -> httpx.MockTransport:
    open_t = datetime.now(UTC) - timedelta(minutes=5)
    close_t = open_t + timedelta(hours=1)
    open_iso = open_t.isoformat().replace("+00:00", "Z")
    close_iso = close_t.isoformat().replace("+00:00", "Z")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/markets"):
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "ticker": "KXTEMPNYCHS-26NOV3012-T55.99",
                            "event_ticker": "KXTEMPNYCHS-26NOV3012",
                            "strike_type": "greater",
                            "floor_strike": 55.99,
                            "open_time": open_iso,
                            "close_time": close_iso,
                        },
                        {
                            "ticker": "KXTEMPNYCHS-26NOV3012-T56.99",
                            "event_ticker": "KXTEMPNYCHS-26NOV3012",
                            "strike_type": "greater",
                            "floor_strike": 56.99,
                            "open_time": open_iso,
                            "close_time": close_iso,
                        },
                        {
                            "ticker": "KXTEMPNYCHS-26NOV3012-B56.5",
                            "event_ticker": "KXTEMPNYCHS-26NOV3012",
                            "strike_type": "between",
                            "floor_strike": 56,
                            "cap_strike": 57,
                            "open_time": open_iso,
                            "close_time": close_iso,
                        },
                    ]
                },
            )
        if path.endswith("/KXTEMPNYCHS-26NOV3012-T55.99/orderbook"):
            return httpx.Response(
                200,
                json={
                    "orderbook_fp": {
                        "yes_dollars": [["0.9200", "50.00"], ["0.9500", "40.50"]],
                        "no_dollars": [["0.0300", "30.00"]],  # YES ask = 0.97
                    }
                },
            )
        if path.endswith("/KXTEMPNYCHS-26NOV3012-T56.99/orderbook"):
            return httpx.Response(
                200,
                json={
                    "orderbook_fp": {
                        "yes_dollars": [["0.4200", "100.00"]],
                        "no_dollars": [["0.5400", "25.75"]],  # YES ask = 0.46, size = 25
                    }
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_kalshi_public_rest_discovery_orderbook_fp_and_dry_run_sniper() -> None:
    async with httpx.AsyncClient(
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        transport=_mock_kalshi_transport(),
    ) as client:
        adapter = KalshiAdapter(
            dry_run=True,
            http_client=client,
            poll_interval_seconds=0.01,
            max_polls=1,
        )
        events = await adapter.fetch_open_events_for_series("KXTEMPNYCHS")
        assert events == ["KXTEMPNYCHS-26NOV3012"]

        rungs = await adapter.fetch_event_rungs(events[0])
        assert len(rungs) == 2
        # `.99` floor strikes normalized to integer °F thresholds
        assert [r.threshold for r in rungs] == [56.0, 57.0]

        book_57 = await adapter.fetch_orderbook(rungs[1].market_id, rungs[1].event_id, 57.0)
        assert book_57.best_bid == pytest.approx(0.42)
        assert book_57.best_bid_size == 100
        assert book_57.best_ask == pytest.approx(0.46)
        assert book_57.best_ask_size == 25  # floored from 25.75

        # Stream into OpeningQuoteSniper in DRY-RUN mode
        surv = np.array([0.96, 0.78])  # T57 strongly underpriced (model 0.78 vs ask 0.46)
        dist = ForecastDistribution(
            event_id=events[0],
            source="log_odds_ensemble",
            reference_value=56.0,
            deltas=[0.0, 1.0],
            survival_probs=surv.tolist(),
            pmf_probs=survival_to_pmf(surv).tolist(),
        )
        sniper = OpeningQuoteSniper(
            adapter=adapter,
            config=SniperConfig(
                exchange=ExchangeName.KALSHI,
                mode=TradingMode.DRY_RUN,
                risk_limits=RiskLimits(max_lots_per_trade=50, min_net_edge=0.10),
            ),
        )
        assert rungs[0].open_time is not None
        sniper.precache_forecast(
            event_id=events[0],
            rungs=rungs,
            open_time=rungs[0].open_time,
            distribution=dist,
        )
        summary = await sniper.run_event(events[0])
        assert summary.updates_processed == 2
        assert len(summary.fills) == 1
        fill = summary.fills[0]
        assert fill.market_id == "KXTEMPNYCHS-26NOV3012-T56.99"
        assert fill.side == OrderSide.BUY_YES
        assert fill.filled_quantity == 25
        assert fill.average_price == pytest.approx(0.46)
        assert fill.status == OrderStatus.DRY_RUN_FILLED
        assert fill.is_dry_run is True


@pytest.mark.asyncio
async def test_public_noaa_weather_feed_combines_metar_hrrr_and_nbm() -> None:
    target_t = datetime(2026, 11, 30, 17, 0, tzinfo=UTC)

    def weather_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "aviationweather.gov" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "icaoId": "KLAX",
                        "obsTime": int((target_t - timedelta(hours=2)).timestamp()),
                        "temp": 16.0,
                        "dewp": 14.0,
                        "wspd": 5,
                        "clouds": [{"cover": "BKN"}],
                    },
                    {
                        "icaoId": "KLAX",
                        "obsTime": int((target_t - timedelta(hours=1)).timestamp()),
                        "temp": 17.2,
                        "dewp": 15.6,
                        "wspd": 8,
                        "clouds": [{"cover": "FEW"}],
                        "rawOb": "KLAX 301553Z 24008KT 10SM FEW015 17/16 A2992 RMK AO2 T01720156",
                    },
                ],
            )
        if "open-meteo.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-11-30T16:00", "2026-11-30T17:00"],
                        "temperature_2m_ncep_hrrr_conus": [61.5, 64.0],
                        "cloud_cover_ncep_hrrr_conus": [80.0, 60.0],
                        "dew_point_2m_ncep_hrrr_conus": [58.0, 58.5],
                        "wind_speed_10m_ncep_hrrr_conus": [6.0, 7.0],
                        "shortwave_radiation_ncep_hrrr_conus": [180.0, 320.0],
                        "temperature_2m_ncep_nbm_conus": [62.0, 63.5],
                    }
                },
            )
        if "mesonet.agron.iastate.edu" in url_str:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"ftime_utc": "2026-11-30T17:00:00.000", "tmp": 64, "tsd": 1.4},
                        {"ftime_utc": "2026-11-30T18:00:00.000", "tmp": 66, "tsd": 1.6},
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(weather_handler)) as client:
        feed = PublicNOAAWeatherFeed(
            metar_client=AviationWeatherMETARClient(client=client),
            open_meteo_client=OpenMeteoNOAAModelClient(client=client),
            iem_nbm_client=IEMNBMBulletinClient(client=client),
        )
        snap, nbm = await feed.fetch_snapshot_and_benchmark(
            station_id="KXTEMPLAXHS",
            event_id="KXTEMPLAXHS-26NOV3012",
            target_time=target_t,
            current_time=target_t - timedelta(hours=1),
        )

    assert resolve_station("KXTEMPLAXHS").station_id == "KLAX"
    assert snap.station_id == "KLAX"
    # T0172 = 17.2 C = 62.96 F
    assert snap.live.actual_value == pytest.approx(62.96, abs=0.02)
    assert snap.live.recent_values == [pytest.approx(60.8, abs=0.05)]
    assert snap.baseline.current_value_forecast == pytest.approx(61.5)
    assert snap.baseline.target_value_forecast == pytest.approx(64.0)
    assert nbm.mean == pytest.approx(63.5)
    assert nbm.std == pytest.approx(1.4)

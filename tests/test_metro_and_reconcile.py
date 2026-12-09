"""Unit tests for Kalshi Metro Weather Index blending and settlement reconciliation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from src.data.live_feeds import AviationWeatherMETARClient, resolve_station
from src.execution.trade_log import (
    append_trade_fills,
    reconcile_settled_trades,
    summarize_trade_log,
)
from src.schemas import OrderFill, OrderSide, OrderStatus


@pytest.mark.asyncio
async def test_metro_index_blends_constituent_stations() -> None:
    station = resolve_station("KXTEMPLAXHS")
    assert station.index_stations == ("KHHR", "KLAX", "KLGB", "KSMO", "KSNA")

    now_ts = int(datetime(2026, 12, 9, 15, 0, tzinfo=UTC).timestamp())
    # KLAX=59.0F, KLGB=50.0F, KSNA=62.6F, KHHR=53.6F, KSMO=55.4F
    mock_records = [
        {"icaoId": "KLAX", "obsTime": now_ts, "temp": 15.0, "dewp": 8.0, "wspd": 6},
        {"icaoId": "KLGB", "obsTime": now_ts, "temp": 10.0, "dewp": 7.0, "wspd": 4},
        {"icaoId": "KSNA", "obsTime": now_ts, "temp": 17.0, "dewp": 9.0, "wspd": 5},
        {"icaoId": "KHHR", "obsTime": now_ts, "temp": 12.0, "dewp": 8.0, "wspd": 5},
        {"icaoId": "KSMO", "obsTime": now_ts, "temp": 13.0, "dewp": 8.0, "wspd": 7},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_records)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metar = AviationWeatherMETARClient(client=client)
        blended = await metar.fetch_metro_latest(station, hours=3)

    # Mean = (59.0 + 50.0 + 62.6 + 53.6 + 55.4) / 5 = 56.12°F
    assert blended.station_id == "KLAX"
    assert blended.actual_value == pytest.approx(56.12, abs=0.02)


@pytest.mark.asyncio
async def test_reconcile_settled_trades_computes_realized_pnl_and_win_rate(tmp_path: Path) -> None:
    log_path = tmp_path / "live_trades.jsonl"
    fills = [
        OrderFill(
            order_id="o1",
            client_order_id="c1",
            event_id="KXTEMPLAXHS-26DEC0810",
            market_id="KXTEMPLAXHS-26DEC0810-T48.99",
            threshold=49.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.FILLED,
            filled_quantity=5,
            average_price=0.50,
            fee_usd=0.09,
            is_dry_run=False,
        ),
        OrderFill(
            order_id="o2",
            client_order_id="c2",
            event_id="KXTEMPMIAH-26DEC0810",
            market_id="KXTEMPMIAH-26DEC0810-T84.99",
            threshold=85.0,
            side=OrderSide.SELL_YES,
            status=OrderStatus.FILLED,
            filled_quantity=4,
            average_price=0.40,
            fee_usd=0.07,
            is_dry_run=False,
        ),
    ]
    append_trade_fills(
        log_path, event_id="KXTEMPLAXHS-26DEC0810", station_id="KLAX", fills=[fills[0]]
    )
    append_trade_fills(
        log_path, event_id="KXTEMPMIAH-26DEC0810", station_id="KMIA", fills=[fills[1]]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("T48.99"):
            return httpx.Response(
                200, json={"market": {"result": "no", "expiration_value": 48.20}}
            )
        return httpx.Response(
            200, json={"market": {"result": "no", "expiration_value": 84.56}}
        )

    async with httpx.AsyncClient(
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        transport=httpx.MockTransport(handler),
    ) as client:
        newly = await reconcile_settled_trades(log_path, http_client=client)

    assert len(newly) == 2
    summary = summarize_trade_log(log_path)
    assert summary.settled_trades == 2
    assert summary.wins == 1
    assert summary.losses == 1
    assert summary.realized_pnl_usd == pytest.approx(-1.06)
    assert summary.by_station_pnl["KLAX"] == pytest.approx(-2.59)
    assert summary.by_station_pnl["KMIA"] == pytest.approx(1.53)

"""Unit tests for low-latency execution: parallel IOCs, reservations, warm sockets, WS deltas."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from src.data.features import LiveSensorReading
from src.execution.adapter import KalshiAdapter, PaperExchangeAdapter
from src.execution.sniper import OpeningQuoteSniper
from src.schemas import (
    ExchangeName,
    ForecastDistribution,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderFill,
    OrderRequest,
    RiskLimits,
    SniperConfig,
)


def _sample_distribution(event_id: str = "EVT-FAST") -> ForecastDistribution:
    return ForecastDistribution(
        event_id=event_id,
        source="ensemble",
        reference_value=60.0,
        deltas=[0.0, 1.0, 2.0, 3.0],
        survival_probs=[0.95, 0.90, 0.85, 0.10],
        pmf_probs=[0.05, 0.05, 0.05, 0.75, 0.10],
    )


def _sample_rungs(
    event_id: str = "EVT-FAST",
    open_time: datetime | None = None,
) -> list[MarketRung]:
    ts = open_time or datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    return [
        MarketRung(
            market_id=f"{event_id}-T{t}",
            event_id=event_id,
            exchange=ExchangeName.PAPER,
            threshold=float(t),
            open_time=ts,
            close_time=ts + timedelta(hours=1),
        )
        for t in (60, 61, 62)
    ]


class _DelayedPaperAdapter(PaperExchangeAdapter):
    """Paper adapter with artificial submit_order latency and optional failure injection."""

    def __init__(
        self,
        rungs: list[MarketRung],
        submit_delay_sec: float = 0.06,
        fail_market_ids: set[str] | None = None,
    ) -> None:
        super().__init__(rungs=rungs)
        self.submit_delay_sec = submit_delay_sec
        self.fail_market_ids = fail_market_ids or set()
        self.warm_called = 0
        self.max_concurrent_submits = 0
        self._active_submits = 0

    async def warm_connection(self) -> None:
        self.warm_called += 1

    async def submit_order(self, order: OrderRequest) -> OrderFill:
        self._active_submits += 1
        self.max_concurrent_submits = max(self.max_concurrent_submits, self._active_submits)
        try:
            await asyncio.sleep(self.submit_delay_sec)
            if order.market_id in self.fail_market_ids:
                raise RuntimeError("Simulated exchange timeout")
            return await super().submit_order(order)
        finally:
            self._active_submits -= 1


@pytest.mark.asyncio
async def test_on_orderbook_batch_submits_iocs_in_parallel_and_prioritizes_highest_edge() -> None:
    open_time = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    rungs = _sample_rungs(open_time=open_time)
    adapter = _DelayedPaperAdapter(rungs=rungs, submit_delay_sec=0.06)

    # Cap total event lots at 25 so only the top 2 edges get full/partial allocation
    cfg = SniperConfig(
        risk_limits=RiskLimits(
            min_net_edge=0.05,
            max_lots_per_trade=15,
            max_lots_per_rung=15,
            max_lots_per_event=25,
            max_notional_per_event_usd=500.0,
            snipe_window_seconds=300.0,
        )
    )
    sniper = OpeningQuoteSniper(
        adapter=adapter,
        config=cfg,
        clock=lambda: open_time + timedelta(seconds=1),
    )
    sniper.precache_forecast("EVT-FAST", rungs, open_time, _sample_distribution())

    snaps = [
        # T60: model=0.95, ask=0.70 -> ~+23% edge (2nd highest)
        OrderbookSnapshot(
            market_id="EVT-FAST-T60",
            event_id="EVT-FAST",
            threshold=60.0,
            timestamp=open_time + timedelta(seconds=1),
            bids=[OrderbookLevel(price=0.65, size=20)],
            asks=[OrderbookLevel(price=0.70, size=20)],
        ),
        # T61: model=0.90, ask=0.40 -> ~+48% edge (HIGHEST)
        OrderbookSnapshot(
            market_id="EVT-FAST-T61",
            event_id="EVT-FAST",
            threshold=61.0,
            timestamp=open_time + timedelta(seconds=1),
            bids=[OrderbookLevel(price=0.35, size=20)],
            asks=[OrderbookLevel(price=0.40, size=20)],
        ),
        # T62: model=0.85, ask=0.72 -> ~+11% edge (3rd highest, should be capped out!)
        OrderbookSnapshot(
            market_id="EVT-FAST-T62",
            event_id="EVT-FAST",
            threshold=62.0,
            timestamp=open_time + timedelta(seconds=1),
            bids=[OrderbookLevel(price=0.68, size=20)],
            asks=[OrderbookLevel(price=0.72, size=20)],
        ),
    ]
    for snap in snaps:
        await adapter.publish_snapshot(snap)

    t0 = time.perf_counter()
    decisions = await sniper.on_orderbook_batch(snaps)
    elapsed = time.perf_counter() - t0

    # Both approved orders (T61=15 lots, T60=10 lots) ran concurrently
    assert adapter.max_concurrent_submits == 2
    assert elapsed < 0.11  # sequential would take >= 0.12s
    assert len(sniper.fills) == 2
    fills_by_market = {f.market_id: f for f in sniper.fills}
    assert fills_by_market["EVT-FAST-T61"].filled_quantity == 15
    assert fills_by_market["EVT-FAST-T60"].filled_quantity == 10
    assert "EVT-FAST-T62" not in fills_by_market
    assert sniper.risk_manager.event_exposure_lots("EVT-FAST") == 25
    assert len(decisions) == 3


@pytest.mark.asyncio
async def test_risk_reservation_released_on_submit_error() -> None:
    open_time = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    rungs = _sample_rungs(open_time=open_time)
    adapter = _DelayedPaperAdapter(
        rungs=rungs,
        submit_delay_sec=0.01,
        fail_market_ids={"EVT-FAST-T61"},
    )
    cfg = SniperConfig(
        risk_limits=RiskLimits(
            min_net_edge=0.05,
            max_lots_per_trade=10,
            max_lots_per_rung=10,
            max_lots_per_event=10,
            max_notional_per_event_usd=100.0,
        )
    )
    sniper = OpeningQuoteSniper(
        adapter=adapter,
        config=cfg,
        clock=lambda: open_time + timedelta(seconds=1),
    )
    sniper.precache_forecast("EVT-FAST", rungs, open_time, _sample_distribution())

    snap = OrderbookSnapshot(
        market_id="EVT-FAST-T61",
        event_id="EVT-FAST",
        threshold=61.0,
        timestamp=open_time + timedelta(seconds=1),
        bids=[OrderbookLevel(price=0.35, size=20)],
        asks=[OrderbookLevel(price=0.40, size=20)],
    )
    await adapter.publish_snapshot(snap)
    decision = await sniper.on_orderbook_snapshot(snap)

    assert decision.fill is None
    assert decision.reason is not None and "Simulated exchange timeout" in decision.reason
    # Reservation must have been released so event exposure is back to 0
    assert sniper.risk_manager.event_exposure_lots("EVT-FAST") == 0
    assert sniper.risk_manager.event_exposure_notional_usd("EVT-FAST") == 0.0

    # Subsequent retry on a working rung should succeed cleanly
    adapter.fail_market_ids.clear()
    retry_decision = await sniper.on_orderbook_snapshot(snap)
    assert retry_decision.fill is not None
    assert retry_decision.fill.filled_quantity == 10


def test_kalshi_ws_v2_snapshot_and_delta_parser() -> None:
    # 1. Initial snapshot in fixed-point dollars
    snap = KalshiAdapter.apply_kalshi_ws_message(
        raw_message={
            "type": "orderbook_snapshot",
            "seq": 10,
            "msg": {
                "market_ticker": "KXTEMPLAXHS-26DEC1416-T59.99",
                "yes_dollars": [["0.55", "40"]],
                "no_dollars": [["0.40", "25"]],
            },
        },
        current_snapshot=None,
        event_id="KXTEMPLAXHS-26DEC1416",
        threshold=60.0,
    )
    assert snap is not None
    assert snap.sequence == 10
    assert snap.best_bid == pytest.approx(0.55)
    assert snap.best_bid_size == 40
    # NO bid at 0.40 == YES ask at 0.60
    assert snap.best_ask == pytest.approx(0.60)
    assert snap.best_ask_size == 25

    # 2. Delta adding liquidity to YES bid at 0.56 (legacy integer cents)
    snap = KalshiAdapter.apply_kalshi_ws_message(
        raw_message={
            "type": "orderbook_delta",
            "seq": 11,
            "msg": {
                "market_ticker": "KXTEMPLAXHS-26DEC1416-T59.99",
                "side": "yes",
                "price": 56,
                "delta": 15,
            },
        },
        current_snapshot=snap,
        event_id="KXTEMPLAXHS-26DEC1416",
        threshold=60.0,
    )
    assert snap is not None
    assert snap.sequence == 11
    assert snap.best_bid == pytest.approx(0.56)
    assert snap.best_bid_size == 15

    # 3. Delta removing the NO bid at 0.40 (fixed-point dollar format) -> YES ask disappears
    snap = KalshiAdapter.apply_kalshi_ws_message(
        raw_message={
            "type": "orderbook_delta",
            "seq": 12,
            "msg": {
                "market_ticker": "KXTEMPLAXHS-26DEC1416-T59.99",
                "side": "no",
                "price_dollars": "0.40",
                "delta_fp": "-25",
            },
        },
        current_snapshot=snap,
        event_id="KXTEMPLAXHS-26DEC1416",
        threshold=60.0,
    )
    assert snap is not None
    assert snap.sequence == 12
    assert snap.best_ask is None


@pytest.mark.asyncio
async def test_kalshi_adapter_warm_connection_hits_exchange_status() -> None:
    paths_hit: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths_hit.append(request.url.path)
        return httpx.Response(200, json={"exchange_active": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        transport=transport,
    ) as client:
        adapter = KalshiAdapter(dry_run=True, http_client=client)
        await adapter.warm_connection()

    assert any(p.endswith("/exchange/status") for p in paths_hit)


@pytest.mark.asyncio
async def test_run_event_background_observation_watcher_refreshes_forecast() -> None:
    open_time = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    rungs = _sample_rungs(open_time=open_time)
    adapter = _DelayedPaperAdapter(rungs=rungs, submit_delay_sec=0.005)
    sniper = OpeningQuoteSniper(adapter=adapter, clock=lambda: open_time + timedelta(seconds=1))
    sniper.precache_forecast(
        "EVT-FAST",
        rungs,
        open_time,
        _sample_distribution(),
        observation_time=open_time - timedelta(minutes=7),
        live_temp_f=60.0,
    )

    refreshed_calls = 0

    async def _watch() -> LiveSensorReading | None:
        return LiveSensorReading(
            station_id="KLAX",
            observed_at=open_time - timedelta(minutes=2),
            actual_value=62.0,
            recent_values=[60.0, 61.0, 62.0],
        )

    def _refresher(reading: LiveSensorReading) -> ForecastDistribution:
        nonlocal refreshed_calls
        refreshed_calls += 1
        return ForecastDistribution(
            event_id="EVT-FAST",
            source="ensemble_refreshed",
            reference_value=reading.actual_value,
            deltas=[0.0, 1.0, 2.0],
            survival_probs=[0.95, 0.80, 0.40],
            pmf_probs=[0.05, 0.15, 0.40, 0.40],
        )

    async def _close_soon() -> None:
        await asyncio.sleep(0.05)
        await adapter.close_stream()

    closer = asyncio.create_task(_close_soon())
    try:
        await sniper.run_event(
            "EVT-FAST",
            observation_watcher=_watch,
            forecast_refresher=_refresher,
            observation_poll_interval_seconds=1.0,
        )
    finally:
        await closer

    assert adapter.warm_called == 1
    assert refreshed_calls >= 1
    cached = sniper.get_cached_forecast("EVT-FAST")
    assert cached is not None
    assert cached.live_temp_f == pytest.approx(62.0)
    assert cached.distribution.source == "ensemble_refreshed"


def test_risk_manager_persists_exposure_across_restarts(tmp_path) -> None:
    from src.execution.risk import RiskManager
    from src.schemas import EdgeSignal, OrderSide, OrderStatus

    state_file = tmp_path / "risk_state_live.json"
    limits = RiskLimits(
        min_net_edge=0.05,
        max_lots_per_trade=10,
        max_lots_per_rung=10,
        max_lots_per_event=50,
        max_notional_per_event_usd=100.0,
        snipe_window_seconds=900.0,
    )
    now = datetime(2026, 12, 15, 1, 2, tzinfo=UTC)

    rm1 = RiskManager(limits=limits, state_path=state_file)
    rm1.record_fill(
        OrderFill(
            order_id="ord-1",
            client_order_id="cid-1",
            event_id="KXTEMPNYCHS-26DEC1421",
            market_id="KXTEMPNYCHS-26DEC1421-T60.99",
            threshold=61.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.FILLED,
            filled_quantity=10,
            average_price=0.45,
            fee_usd=0.18,
            is_dry_run=False,
        )
    )
    assert state_file.exists()

    # Simulate a new process 5 minutes later loading the same state file
    rm2 = RiskManager(limits=limits, state_path=state_file)
    assert rm2.rung_exposure_lots("KXTEMPNYCHS-26DEC1421", "KXTEMPNYCHS-26DEC1421-T60.99") == 10

    sig = EdgeSignal(
        event_id="KXTEMPNYCHS-26DEC1421",
        market_id="KXTEMPNYCHS-26DEC1421-T60.99",
        threshold=61.0,
        side=OrderSide.BUY_YES,
        model_prob=0.80,
        executable_price=0.45,
        fee_per_contract=0.018,
        gross_edge=0.35,
        net_edge=0.33,
        available_size=20,
        timestamp=now,
    )
    res = rm2.check_and_size(sig, market_open_time=now, now=now)
    assert res.approved is False
    assert res.reason is not None and "Per-rung lot cap reached" in res.reason


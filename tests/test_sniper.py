"""Async unit & integration tests for OrderbookWebSocketClient and OpeningQuoteSniper."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from src.execution.adapter import PaperExchangeAdapter
from src.execution.edge import KalshiFeeModel
from src.execution.sniper import OpeningQuoteSniper
from src.execution.ws_client import EventOrderbookState
from src.models.base import survival_to_pmf
from src.models.benchmark_feed import GaussianBenchmarkAdapter
from src.models.ensemble import LogOddsEnsemble
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.schemas import (
    ExchangeName,
    ForecastDistribution,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderSide,
    OrderStatus,
    RiskLimits,
    SniperConfig,
    TradingMode,
)


def _sample_rungs(event_id: str, open_time: datetime) -> list[MarketRung]:
    return [
        MarketRung(
            market_id=f"{event_id}-T{t}",
            event_id=event_id,
            exchange=ExchangeName.PAPER,
            threshold=float(t),
            delta_from_spot=float(t - 70),
            open_time=open_time,
            close_time=open_time + timedelta(hours=1),
        )
        for t in (70, 71, 72, 73)
    ]


def test_event_orderbook_state_reconstructs_cdf_and_detects_arbitrage() -> None:
    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    rungs = _sample_rungs("EV-ARB", open_t)
    state = EventOrderbookState("EV-ARB", rungs)

    # Normal monotone quotes on 70 and 73; genuine vertical-spread arb between T71 (ask 0.60) and T72 (bid 0.65)
    state.update_snapshot(
        OrderbookSnapshot(
            market_id="EV-ARB-T70",
            event_id="EV-ARB",
            threshold=70.0,
            bids=[OrderbookLevel(price=0.90, size=100)],
            asks=[OrderbookLevel(price=0.94, size=100)],
        )
    )
    state.update_snapshot(
        OrderbookSnapshot(
            market_id="EV-ARB-T71",
            event_id="EV-ARB",
            threshold=71.0,
            bids=[OrderbookLevel(price=0.56, size=100)],
            asks=[OrderbookLevel(price=0.60, size=100)],
        )
    )
    state.update_snapshot(
        OrderbookSnapshot(
            market_id="EV-ARB-T72",
            event_id="EV-ARB",
            threshold=72.0,
            bids=[OrderbookLevel(price=0.65, size=100)],
            asks=[OrderbookLevel(price=0.70, size=100)],
        )
    )
    state.update_snapshot(
        OrderbookSnapshot(
            market_id="EV-ARB-T73",
            event_id="EV-ARB",
            threshold=73.0,
            bids=[OrderbookLevel(price=0.10, size=100)],
            asks=[OrderbookLevel(price=0.15, size=100)],
        )
    )

    cdf = state.reconstruct_market_implied_cdf()
    assert cdf.thresholds == [70.0, 71.0, 72.0, 73.0]
    assert cdf.bid_survival == [0.90, 0.56, 0.65, 0.10]
    assert cdf.ask_survival == [0.94, 0.60, 0.70, 0.15]
    assert cdf.implied_pmf is not None
    assert sum(cdf.implied_pmf) == pytest.approx(1.0, abs=1e-12)
    assert len(cdf.arbitrage_violations) == 1
    assert cdf.arbitrage_violations[0].lower_market_id == "EV-ARB-T71"
    assert cdf.arbitrage_violations[0].higher_market_id == "EV-ARB-T72"
    assert cdf.arbitrage_violations[0].gross_lock_in == pytest.approx(0.05)

    # Test incremental level delta removes top ask
    updated = state.apply_level_delta("EV-ARB-T72", "ask", 0.70, 0)
    assert updated.best_ask is None


@pytest.mark.asyncio
async def test_opening_quote_sniper_snipes_mispriced_long_and_short_rungs() -> None:
    event_id = "KXTEMP-LAX-08"
    open_time = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    quote_time = open_time + timedelta(seconds=1)
    rungs = _sample_rungs(event_id, open_time)

    # Pre-cached skewed ensemble distribution:
    # P(>=70)=0.97, P(>=71)=0.90, P(>=72)=0.82 (underpriced by MM), P(>=73)=0.12 (overpriced by MM)
    surv = np.array([0.97, 0.90, 0.82, 0.12])
    pmf = survival_to_pmf(surv)
    dist = ForecastDistribution(
        event_id=event_id,
        source="log_odds_ensemble",
        reference_value=70.0,
        deltas=[0.0, 1.0, 2.0, 3.0],
        survival_probs=surv.tolist(),
        pmf_probs=pmf.tolist(),
        generated_at=open_time - timedelta(seconds=15),
    )

    adapter = PaperExchangeAdapter(fee_model=KalshiFeeModel(), rungs=rungs)
    config = SniperConfig(
        exchange=ExchangeName.PAPER,
        mode=TradingMode.DRY_RUN,
        risk_limits=RiskLimits(
            max_lots_per_trade=50,
            max_lots_per_rung=50,
            max_lots_per_event=200,
            max_notional_per_event_usd=300.0,
            daily_max_loss_usd=200.0,
            min_net_edge=0.10,
        ),
    )
    sniper = OpeningQuoteSniper(adapter=adapter, config=config, clock=lambda: quote_time)
    sniper.precache_forecast(event_id=event_id, rungs=rungs, open_time=open_time, distribution=dist)

    # Opening MM quotes:
    # - T70: fair (bid 0.94, ask 0.97) -> NO TRADE
    # - T71: fair (bid 0.86, ask 0.90) -> NO TRADE
    # - T72: ask 0.46 vs model 0.82 -> LONG YES (+34% net edge), capped at max_lots_per_trade=50!
    # - T73: bid 0.35 vs model 0.12 -> SHORT YES (+21% net edge), capped at available_size=40!
    snapshots = [
        OrderbookSnapshot(
            market_id=f"{event_id}-T70",
            event_id=event_id,
            threshold=70.0,
            timestamp=quote_time,
            bids=[OrderbookLevel(price=0.94, size=100)],
            asks=[OrderbookLevel(price=0.97, size=100)],
        ),
        OrderbookSnapshot(
            market_id=f"{event_id}-T71",
            event_id=event_id,
            threshold=71.0,
            timestamp=quote_time,
            bids=[OrderbookLevel(price=0.86, size=100)],
            asks=[OrderbookLevel(price=0.90, size=100)],
        ),
        OrderbookSnapshot(
            market_id=f"{event_id}-T72",
            event_id=event_id,
            threshold=72.0,
            timestamp=quote_time,
            bids=[OrderbookLevel(price=0.42, size=100)],
            asks=[OrderbookLevel(price=0.46, size=100)],
        ),
        OrderbookSnapshot(
            market_id=f"{event_id}-T73",
            event_id=event_id,
            threshold=73.0,
            timestamp=quote_time,
            bids=[OrderbookLevel(price=0.35, size=40)],
            asks=[OrderbookLevel(price=0.39, size=40)],
        ),
    ]

    async def _publish() -> None:
        for s in snapshots:
            await adapter.publish_snapshot(s)
        await adapter.close_stream()

    summary, _ = await asyncio.gather(sniper.run_event(event_id), _publish())

    assert summary.updates_processed == 4
    assert len(summary.fills) == 2
    assert summary.kill_switch_triggered is False

    fill_by_mkt = {f.market_id: f for f in summary.fills}
    long_fill = fill_by_mkt[f"{event_id}-T72"]
    assert long_fill.side == OrderSide.BUY_YES
    assert long_fill.filled_quantity == 50  # capped by max_lots_per_trade
    assert long_fill.average_price == pytest.approx(0.46)
    assert long_fill.status == OrderStatus.DRY_RUN_FILLED
    assert long_fill.is_dry_run is True

    short_fill = fill_by_mkt[f"{event_id}-T73"]
    assert short_fill.side == OrderSide.SELL_YES
    assert short_fill.filled_quantity == 40  # capped by available depth
    assert short_fill.average_price == pytest.approx(0.35)


@pytest.mark.asyncio
async def test_sniper_halts_immediately_when_kill_switch_triggers() -> None:
    event_id = "KXTEMP-KILL"
    open_time = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    quote_time = open_time + timedelta(seconds=1)
    rungs = _sample_rungs(event_id, open_time)

    surv = np.array([0.99, 0.95, 0.90, 0.85])
    dist = ForecastDistribution(
        event_id=event_id,
        source="log_odds_ensemble",
        reference_value=70.0,
        deltas=[0.0, 1.0, 2.0, 3.0],
        survival_probs=surv.tolist(),
        pmf_probs=survival_to_pmf(surv).tolist(),
    )

    adapter = PaperExchangeAdapter(rungs=rungs)
    config = SniperConfig(
        mode=TradingMode.DRY_RUN,
        risk_limits=RiskLimits(daily_max_loss_usd=100.0, min_net_edge=0.10),
    )
    sniper = OpeningQuoteSniper(adapter=adapter, config=config, clock=lambda: quote_time)
    sniper.precache_forecast(event_id=event_id, rungs=rungs, open_time=open_time, distribution=dist)

    # Trip daily max-loss kill switch before quote arrival
    sniper.risk_manager.record_realized_pnl(-120.0, trade_date=quote_time.date())
    assert sniper.risk_manager.kill_switch_triggered

    snap = OrderbookSnapshot(
        market_id=f"{event_id}-T72",
        event_id=event_id,
        threshold=72.0,
        timestamp=quote_time,
        bids=[OrderbookLevel(price=0.40, size=100)],
        asks=[OrderbookLevel(price=0.44, size=100)],
    )
    decision = await sniper.on_orderbook_snapshot(snap)
    assert decision.fill is None
    assert decision.risk_result is not None and not decision.risk_result.approved
    assert len(adapter.submitted_orders) == 0


def test_sniper_blocks_live_mode_without_authorization() -> None:
    adapter = PaperExchangeAdapter()
    live_cfg = SniperConfig(mode=TradingMode.LIVE)
    with pytest.raises(PermissionError):
        OpeningQuoteSniper(adapter=adapter, config=live_cfg)


def test_sniper_precache_from_full_three_model_pipeline() -> None:
    rng = np.random.default_rng(11)
    deltas = (-1.0, 0.0, 1.0, 2.0)
    X_train = rng.normal(size=(80, 5))
    y_train = np.clip(np.round(X_train[:, 0] + rng.normal(0.0, 0.7, size=80)), -1.0, 2.0)

    xgb_model = LadderXGBModel(deltas=deltas, xgb_params={"n_estimators": 15, "max_depth": 2}).fit(
        X_train, y_train
    )
    mlp_model = LadderMLPModel(deltas=deltas, epochs=10, batch_size=16).fit(X_train, y_train)
    bench = GaussianBenchmarkAdapter(mean=71.0, std=1.4)
    ensemble = LogOddsEnsemble()

    open_time = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    rungs = _sample_rungs("EV-PIPE", open_time)
    sniper = OpeningQuoteSniper(adapter=PaperExchangeAdapter(rungs=rungs))

    cached = sniper.precache_from_pipeline(
        event_id="EV-PIPE",
        rungs=rungs,
        open_time=open_time,
        feature_vector=X_train[0],
        reference_value=70.0,
        ladder_model=xgb_model,
        nn_model=mlp_model,
        benchmark_adapter=bench,
        ensemble=ensemble,
    )
    assert cached.event_id == "EV-PIPE"
    assert sum(cached.distribution.pmf_probs) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(cached.distribution.survival_probs) <= 1e-12)

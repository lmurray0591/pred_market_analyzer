"""Unit tests for passive maker/hybrid quoting, resting risk reservation, and solar_flux fixes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from src.data.features import DisagreementFeatureBuilder
from src.data.live_feeds import OpenMeteoNOAAModelClient
from src.execution.adapter import PaperExchangeAdapter
from src.execution.edge import EdgeCalculator, KalshiFeeModel
from src.execution.sniper import OpeningQuoteSniper
from src.models.base import survival_to_pmf
from src.schemas import (
    ExchangeName,
    ExecutionStyle,
    ForecastDistribution,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderSide,
    OrderStatus,
    OrderType,
    RiskLimits,
    SniperConfig,
    TradingMode,
)


def test_evaluate_maker_rung_steps_inside_wide_spread_without_crossing() -> None:
    limits = RiskLimits(
        max_lots_per_trade=8,
        max_lots_per_rung=8,
        max_lots_per_event=16,
        min_net_edge=0.12,
        min_executable_price=0.35,
        max_executable_price=0.65,
    )
    calc = EdgeCalculator(fee_model=KalshiFeeModel(), risk_limits=limits)

    # Wide 12c spread: bid=0.36, ask=0.48. Model=0.55.
    # Taker BUY_YES @ 0.48 has gross_edge=0.07 < 0.12 -> None.
    snap = OrderbookSnapshot(
        market_id="KXTEMPCHIHS-26DEC0718-T39.99",
        event_id="KXTEMPCHIHS-26DEC0718",
        threshold=40.0,
        bids=[OrderbookLevel(price=0.36, size=3)],
        asks=[OrderbookLevel(price=0.48, size=3)],
    )
    assert calc.evaluate_rung(snap, model_prob=0.55) is None

    maker_sig = calc.evaluate_maker_rung(snap, model_prob=0.55)
    assert maker_sig is not None
    assert maker_sig.is_maker is True
    assert maker_sig.side == OrderSide.BUY_YES
    # Improves best_bid (0.36) by 1c -> 0.37, strictly < best_ask (0.48)
    assert maker_sig.executable_price == pytest.approx(0.37)
    assert maker_sig.available_size == 8
    assert maker_sig.net_edge >= 0.12


@pytest.mark.asyncio
async def test_hybrid_sniper_posts_resting_maker_order_and_reserves_risk() -> None:
    now = datetime(2026, 12, 7, 18, 1, tzinfo=UTC)
    open_t = now - timedelta(seconds=30)
    rung = MarketRung(
        market_id="KXTEMPMIAH-26DEC0718-T83.99",
        event_id="KXTEMPMIAH-26DEC0718",
        threshold=84.0,
        open_time=open_t,
        close_time=open_t + timedelta(hours=1),
    )
    adapter = PaperExchangeAdapter(rungs=[rung])
    limits = RiskLimits(
        max_lots_per_trade=8,
        max_lots_per_rung=8,
        max_lots_per_event=16,
        min_net_edge=0.12,
        min_executable_price=0.35,
        max_executable_price=0.65,
    )
    config = SniperConfig(
        exchange=ExchangeName.PAPER,
        mode=TradingMode.DRY_RUN,
        execution_style=ExecutionStyle.HYBRID,
        maker_ttl_seconds=0.01,
        risk_limits=limits,
    )
    sniper = OpeningQuoteSniper(adapter=adapter, config=config, clock=lambda: now)

    # Fractional reference_value (83.4°F -> delta +0.6°F for T=84.0)
    surv = np.array([0.56])
    dist = ForecastDistribution(
        event_id=rung.event_id,
        source="ensemble",
        reference_value=83.4,
        deltas=[0.6],
        survival_probs=surv.tolist(),
        pmf_probs=survival_to_pmf(surv).tolist(),
    )
    assert dist.prob_at_or_above(84.0) == pytest.approx(0.56)
    sniper.precache_forecast(rung.event_id, [rung], open_t, dist)

    snap = OrderbookSnapshot(
        market_id=rung.market_id,
        event_id=rung.event_id,
        threshold=84.0,
        timestamp=now,
        bids=[OrderbookLevel(price=0.38, size=2)],
        asks=[OrderbookLevel(price=0.50, size=2)],
    )
    # Publish twice to verify second poll does NOT double-post above rung cap (8 lots)
    await adapter.publish_snapshot(snap)
    await adapter.publish_snapshot(snap)
    await adapter.close_stream()

    summary = await sniper.run_event(rung.event_id)
    assert len(summary.fills) == 1
    fill = summary.fills[0]
    assert fill.status == OrderStatus.RESTING
    assert fill.filled_quantity == 0
    assert fill.resting_quantity == 8
    assert fill.average_price == pytest.approx(0.39)
    assert adapter.submitted_orders[0].order_type == OrderType.LIMIT
    assert sniper.risk_manager.rung_exposure_lots(rung.event_id, rung.market_id) == 8


def test_nighttime_zero_shortwave_radiation_sets_zero_solar_flux_and_nighttime() -> None:
    t0 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC)  # Midnight PST (08:00 UTC!)
    t1 = t0 + timedelta(hours=1)
    payload: dict[str, object] = {
        "hourly": {
            "time": ["2026-12-07T08:00", "2026-12-07T09:00"],
            "temperature_2m_ncep_hrrr_conus": [52.0, 51.0],
            "cloud_cover_ncep_hrrr_conus": [0.0, 0.0],  # Clear midnight sky
            "dew_point_2m_ncep_hrrr_conus": [45.0, 45.0],
            "wind_speed_10m_ncep_hrrr_conus": [4.0, 4.0],
            "shortwave_radiation_ncep_hrrr_conus": [0.0, 0.0],
            "temperature_2m_ncep_nbm_conus": [52.0, 51.2],
        }
    }
    baseline, _ = OpenMeteoNOAAModelClient.parse_open_meteo_payload(payload, t0, t1)
    assert baseline.covariates["solar_flux"] == pytest.approx(0.0)

    from src.data.features import FeatureSnapshot, LiveSensorReading

    snap = FeatureSnapshot(
        event_id="EV-NIGHT",
        station_id="KLAX",
        target_time=t1,
        baseline=baseline,
        live=LiveSensorReading(
            station_id="KLAX",
            observed_at=t0,
            actual_value=52.2,
            recent_values=[53.0, 52.5],
            covariates={"cloud_cover": 0.0, "dewpoint": 45.0, "wind_speed": 4.0, "solar_flux": 0.0},
        ),
    )
    feats = DisagreementFeatureBuilder().to_feature_dict(snap)
    assert feats["is_daytime"] == pytest.approx(0.0)

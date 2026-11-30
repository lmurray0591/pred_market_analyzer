"""Unit tests for strict Pydantic v2 schema validation and live-mode safety gating."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from src.schemas import (
    LIVE_TRADING_CONFIRMATION_PHRASE,
    ExchangeName,
    ForecastDistribution,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    RiskLimits,
    SniperConfig,
    TradingMode,
)


def test_market_rung_rejects_invalid_close_time() -> None:
    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    with pytest.raises(ValidationError, match="close_time must be strictly after open_time"):
        MarketRung(
            market_id="KXTEMP-LAX-72",
            event_id="KXTEMP-LAX-08",
            exchange=ExchangeName.KALSHI,
            threshold=72.0,
            open_time=open_t,
            close_time=open_t - timedelta(minutes=5),
        )


def test_orderbook_snapshot_sorts_levels_and_detects_crossed_book() -> None:
    snap = OrderbookSnapshot(
        market_id="KXTEMP-LAX-72",
        event_id="KXTEMP-LAX-08",
        threshold=72.0,
        bids=[
            OrderbookLevel(price=0.40, size=50),
            OrderbookLevel(price=0.44, size=100),
        ],
        asks=[
            OrderbookLevel(price=0.52, size=80),
            OrderbookLevel(price=0.48, size=100),
        ],
    )
    assert snap.best_bid == 0.44
    assert snap.best_bid_size == 100
    assert snap.best_ask == 0.48
    assert snap.best_ask_size == 100
    assert snap.spread == pytest.approx(0.04)
    assert snap.midpoint == pytest.approx(0.46)
    assert not snap.is_crossed

    crossed = OrderbookSnapshot(
        market_id="KXTEMP-LAX-72",
        event_id="KXTEMP-LAX-08",
        threshold=72.0,
        bids=[OrderbookLevel(price=0.50, size=10)],
        asks=[OrderbookLevel(price=0.49, size=10)],
    )
    assert crossed.is_crossed


def test_forecast_distribution_enforces_monotonicity_and_normalization() -> None:
    # Valid distribution
    dist = ForecastDistribution(
        event_id="EV1",
        source="ladder_xgb",
        reference_value=70.0,
        deltas=[-1.0, 0.0, 1.0],
        survival_probs=[0.90, 0.60, 0.20],
        pmf_probs=[0.10, 0.30, 0.40, 0.20],
    )
    assert dist.thresholds == [69.0, 70.0, 71.0]
    assert dist.prob_at_or_above(71.0) == pytest.approx(0.20)
    assert dist.prob_at_or_above(75.0) is None

    # Non-monotone survival rejected
    with pytest.raises(ValidationError, match="non-increasing"):
        ForecastDistribution(
            event_id="EV1",
            source="bad",
            reference_value=70.0,
            deltas=[-1.0, 0.0, 1.0],
            survival_probs=[0.50, 0.70, 0.20],
            pmf_probs=[0.50, 0.0, 0.30, 0.20],
        )

    # Unnormalized PMF rejected
    with pytest.raises(ValidationError, match="sum to 1.0"):
        ForecastDistribution(
            event_id="EV1",
            source="bad",
            reference_value=70.0,
            deltas=[-1.0, 0.0],
            survival_probs=[0.80, 0.40],
            pmf_probs=[0.20, 0.40, 0.30],  # sums to 0.90
        )


def test_risk_limits_consistency_validation() -> None:
    with pytest.raises(ValidationError, match="max_lots_per_rung"):
        RiskLimits(max_lots_per_trade=100, max_lots_per_rung=50)

    with pytest.raises(ValidationError):
        RiskLimits(min_executable_price=0.60, max_executable_price=0.55)


def test_sniper_config_defaults_to_dry_run_and_blocks_unauthorized_live() -> None:
    default_cfg = SniperConfig()
    assert default_cfg.mode == TradingMode.DRY_RUN
    assert default_cfg.is_dry_run is True
    default_cfg.validate_live_authorization(has_credentials=False)

    # LIVE without credentials fails
    live_no_creds = SniperConfig(
        mode=TradingMode.LIVE,
        confirm_live_trading=True,
        live_confirmation_phrase=LIVE_TRADING_CONFIRMATION_PHRASE,
    )
    with pytest.raises(PermissionError, match="credentials"):
        live_no_creds.validate_live_authorization(has_credentials=False)

    # LIVE without confirmation flag fails
    live_no_confirm = SniperConfig(
        mode=TradingMode.LIVE,
        confirm_live_trading=False,
        live_confirmation_phrase=LIVE_TRADING_CONFIRMATION_PHRASE,
    )
    with pytest.raises(PermissionError, match="confirm_live_trading"):
        live_no_confirm.validate_live_authorization(has_credentials=True)

    # LIVE with wrong phrase fails
    live_bad_phrase = SniperConfig(
        mode=TradingMode.LIVE,
        confirm_live_trading=True,
        live_confirmation_phrase="YES",
    )
    with pytest.raises(PermissionError, match="live_confirmation_phrase"):
        live_bad_phrase.validate_live_authorization(has_credentials=True)

    # LIVE with credentials + confirmation + exact phrase passes
    live_ok = SniperConfig(
        mode=TradingMode.LIVE,
        confirm_live_trading=True,
        live_confirmation_phrase=LIVE_TRADING_CONFIRMATION_PHRASE,
    )
    live_ok.validate_live_authorization(has_credentials=True)

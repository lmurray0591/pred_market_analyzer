"""Shared pytest fixtures for arbitrage unit tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from arbitrage.config import ArbConfig
from arbitrage.paper_trader import PaperLedger
from arbitrage.schemas import League, MarketCategory, Venue, VenueQuote


@pytest.fixture
def tmp_config(tmp_path: Path) -> ArbConfig:
    return ArbConfig(
        db_path=tmp_path / "paper_ledger.db",
        audit_dir=tmp_path / "audit",
        bankroll_usd=1000.0,
        max_stake_per_trade_usd=50.0,
        max_exposure_per_event_usd=100.0,
        daily_max_loss_usd=50.0,
    )


@pytest.fixture
def tmp_ledger(tmp_config: ArbConfig) -> PaperLedger:
    return PaperLedger(
        db_path=tmp_config.db_path,
        audit_dir=tmp_config.audit_dir,
        config=tmp_config,
    )


@pytest.fixture
def base_utc() -> datetime:
    return datetime(2026, 12, 27, 21, 25, tzinfo=UTC)


@pytest.fixture
def sample_kalshi_nfl_quote(base_utc: datetime) -> VenueQuote:
    return VenueQuote(
        venue=Venue.KALSHI,
        event_key="nfl:2026-12-27:SF@KC",
        outcome_entity_id="SF",
        venue_market_id="KXNFLGAME-26DEC27SFKC-SF",
        venue_side_label="YES",
        yes_bid=0.50,
        yes_ask=0.52,
        yes_bid_size=500.0,
        yes_ask_size=500.0,
        series_ticker="KXNFLGAME",
        is_maker_fee_series=True,
        category=MarketCategory.SPORTS_ML,
        league=League.NFL,
        home_entity_id="KC",
        away_entity_id="SF",
        display_name="SF @ KC (SF YES)",
        start_time_utc=base_utc,
        settlement_time_utc=base_utc + timedelta(hours=4),
        is_regular_season=True,
    )

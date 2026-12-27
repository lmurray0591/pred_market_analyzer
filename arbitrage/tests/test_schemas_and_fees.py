"""Unit tests for canonical schemas, invariants, fee schedules, and devigging math."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from arbitrage.fees import (
    american_to_decimal,
    blend_sharp_consensus,
    decimal_to_american,
    kalshi_maker_fee,
    kalshi_taker_fee,
    multiplicative_devig,
    polymarket_us_maker_fee,
    polymarket_us_taker_fee,
    power_devig,
)
from arbitrage.schemas import (
    CanonicalEvent,
    League,
    MarketCategory,
    MatchedMarketPair,
    SettlementRuleCompat,
    Venue,
    VenueQuote,
)


def test_venue_quote_rejects_crossed_book() -> None:
    with pytest.raises(ValidationError, match="Crossed orderbook"):
        VenueQuote(
            venue=Venue.KALSHI,
            event_key="nfl:2026-12-27:SF@KC",
            outcome_entity_id="SF",
            venue_market_id="KXNFLGAME-26DEC27SFKC-SF",
            venue_side_label="YES",
            yes_bid=0.55,
            yes_ask=0.55,
            yes_bid_size=100.0,
            yes_ask_size=100.0,
        )

    with pytest.raises(ValidationError, match="Crossed orderbook"):
        VenueQuote(
            venue=Venue.POLYMARKET_US,
            event_key="nfl:2026-12-27:SF@KC",
            outcome_entity_id="SF",
            venue_market_id="aec-nfl-sf-kc-2026-12-27-v2",
            venue_side_label="LONG",
            yes_bid=0.60,
            yes_ask=0.58,
        )


def test_matched_market_pair_enforces_orientation_invariant() -> None:
    now = datetime(2026, 12, 27, 21, 0, tzinfo=UTC)
    ev = CanonicalEvent(
        event_key="nba:2026-12-27:BOS@LAL",
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=3),
        home_entity_id="LAL",
        away_entity_id="BOS",
        outcome_entity_id="BOS",
        display_name="BOS @ LAL",
    )
    leg_a = VenueQuote(
        venue=Venue.KALSHI,
        event_key=ev.event_key,
        outcome_entity_id="BOS",
        venue_market_id="KXNBAGAME-26DEC27BOSLAL-BOS",
        venue_side_label="YES",
        yes_bid=0.51,
        yes_ask=0.52,
    )
    leg_b = VenueQuote(
        venue=Venue.POLYMARKET_US,
        event_key=ev.event_key,
        outcome_entity_id="BOS",
        venue_market_id="aec-nba-bos-lal-2026-12-27",
        venue_side_label="LONG",
        yes_bid=0.51,
        yes_ask=0.52,
    )

    with pytest.raises(ValidationError, match="side_orientation_verified"):
        MatchedMarketPair(
            pair_id="pair-invalid",
            event=ev,
            leg_a=leg_a,
            leg_b=leg_b,
            leg_a_buys_outcome_yes=True,
            leg_b_buys_outcome_yes=True,
            settlement_compat=SettlementRuleCompat.VERIFIED_COMPATIBLE,
            side_orientation_verified=False,
        )

    # Allowed when BLOCKED
    blocked_pair = MatchedMarketPair(
        pair_id="pair-blocked",
        event=ev,
        leg_a=leg_a,
        leg_b=leg_b,
        leg_a_buys_outcome_yes=True,
        leg_b_buys_outcome_yes=True,
        settlement_compat=SettlementRuleCompat.BLOCKED,
        warning_codes=("SIDE_ORIENTATION_UNVERIFIED",),
        side_orientation_verified=False,
    )
    assert blocked_pair.settlement_compat == SettlementRuleCompat.BLOCKED


def test_kalshi_direct_member_taker_and_maker_fees() -> None:
    # Direct member $0.0001 precision at p=0.50, 0.25, 0.10
    assert kalshi_taker_fee(1, 0.50, direct_member=True) == pytest.approx(0.0175)
    assert kalshi_taker_fee(1, 0.25, direct_member=True) == pytest.approx(
        0.0132
    )  # 0.013125 -> 0.0132
    assert kalshi_taker_fee(1, 0.10, direct_member=True) == pytest.approx(0.0063)
    assert kalshi_taker_fee(100, 0.50, direct_member=True) == pytest.approx(1.75)

    # Non-direct $0.01 rounding
    assert kalshi_taker_fee(1, 0.50, direct_member=False) == pytest.approx(0.02)

    # Designated NFL maker fee (0.0175 * C * p * (1-p)) vs $0 standard maker
    assert kalshi_maker_fee(
        100, 0.50, series_ticker="KXNFLGAME", direct_member=True
    ) == pytest.approx(0.4375)
    assert kalshi_maker_fee(100, 0.50, series_ticker="KXNBAGAME", direct_member=True) == 0.0
    assert kalshi_maker_fee(100, 0.50, series_ticker="KXOSCARPIC", direct_member=True) == 0.0


def test_polymarket_us_post_dec31_fees() -> None:
    assert polymarket_us_taker_fee(100, 0.50) == pytest.approx(1.7375)
    assert polymarket_us_taker_fee(1, 0.25) == pytest.approx(0.0695 * 0.25 * 0.75)
    assert polymarket_us_maker_fee(100, 0.50) == 0.0


def test_odds_conversion_and_devigging() -> None:
    assert american_to_decimal(-110) == pytest.approx(1.9090909, rel=1e-5)
    assert american_to_decimal(115) == pytest.approx(2.15)
    assert decimal_to_american(2.15) == 115
    assert decimal_to_american(1.9090909) == -110

    # Symmetric -105/-105 -> both power and multiplicative yield 0.50 / 0.50
    q = 1.0 / american_to_decimal(-105)
    p_pow = power_devig([q, q])
    p_mul = multiplicative_devig([q, q])
    assert p_pow[0] == pytest.approx(0.5, abs=1e-9)
    assert p_mul[0] == pytest.approx(0.5, abs=1e-9)

    # Asymmetric favorite/longshot (-300/+260): power devig penalizes longshot more
    q_fav = 1.0 / american_to_decimal(-300)
    q_dog = 1.0 / american_to_decimal(260)
    pow_probs = power_devig([q_fav, q_dog])
    mul_probs = multiplicative_devig([q_fav, q_dog])
    assert sum(pow_probs) == pytest.approx(1.0, abs=1e-9)
    assert pow_probs[0] > mul_probs[0]  # Favorite gets higher fair prob under power devig

    # Consensus blending weights tighter overround book more heavily
    blended = blend_sharp_consensus([(0.56, 1.02), (0.52, 1.06)])
    assert 0.54 < blended < 0.56

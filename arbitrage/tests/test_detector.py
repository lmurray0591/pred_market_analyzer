"""Unit tests for all 3 detection engines: Sharp +EV, Book->Exchange Arb, and Entertainment."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from arbitrage.config import ArbConfig
from arbitrage.detector import (
    detect_book_exchange_arbs,
    detect_entertainment_dislocations,
    detect_ev_signals,
)
from arbitrage.matcher import match_quotes
from arbitrage.schemas import (
    ExecutionRole,
    League,
    MarketCategory,
    SignalStrategy,
    Venue,
    VenueQuote,
)


def test_engine1_sharp_ev_maker_preferred_and_kelly_bounds(
    tmp_config: ArbConfig, sample_kalshi_nfl_quote: VenueQuote
) -> None:
    # Sharp consensus = 0.56 on SF; Kalshi bid 0.50 / ask 0.52 (2c spread -> maker 0.51)
    sharp = {("nfl:2026-12-27:SF@KC", "SF"): (0.56, (Venue.PINNACLE, Venue.CIRCA))}
    signals = detect_ev_signals([sample_kalshi_nfl_quote], sharp, config=tmp_config)
    assert len(signals) == 1
    sig = signals[0]
    assert sig.target_side == "BUY_YES"
    assert sig.execution_role == ExecutionRole.MAKER
    assert sig.target_price == pytest.approx(0.51)
    assert sig.net_edge >= tmp_config.min_ev_maker
    assert sig.kelly_fraction == pytest.approx(0.25)
    assert sig.recommended_stake_usd <= tmp_config.max_stake_per_trade_usd

    # Extreme tail price (<0.05) should be rejected
    tail_q = sample_kalshi_nfl_quote.model_copy(update={"yes_bid": 0.02, "yes_ask": 0.03})
    assert (
        detect_ev_signals(
            [tail_q], {("nfl:2026-12-27:SF@KC", "SF"): (0.09, (Venue.PINNACLE,))}, config=tmp_config
        )
        == []
    )


def test_engine2_book_exchange_arb_net_roi_and_settlement_blocks(
    tmp_config: ArbConfig, base_utc: datetime
) -> None:
    # NBA verified compatible: DraftKings BOS +125 (2.25) vs Kalshi BOS bid 0.54 (NO ask 0.46)
    # Stake $100 -> payout $225 -> hedge 225 Kalshi NO @ $0.46 (+ fee + slip) -> +7.9% net ROI
    q_dk = VenueQuote(
        venue=Venue.DRAFTKINGS,
        event_key="nba:2026-12-27:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="dk-nba-bos",
        venue_side_label="ML_AWAY",
        yes_ask=round(1.0 / 2.25, 4),
        yes_ask_size=1000.0,
        american_odds=125,
        decimal_odds=2.25,
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        start_time_utc=base_utc,
        settlement_time_utc=base_utc + timedelta(hours=3),
    )
    q_kalshi = VenueQuote(
        venue=Venue.KALSHI,
        event_key="nba:2026-12-27:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="KXNBAGAME-26DEC27BOSLAL-BOS",
        venue_side_label="YES",
        yes_bid=0.54,
        yes_ask=0.55,
        yes_bid_size=500.0,
        yes_ask_size=500.0,
        series_ticker="KXNBAGAME",
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        start_time_utc=base_utc,
        settlement_time_utc=base_utc + timedelta(hours=3),
    )

    pairs = match_quotes([q_dk], [q_kalshi], hedge_mode=True)
    arbs = detect_book_exchange_arbs(pairs, config=tmp_config)
    assert len(arbs) == 1
    arb = arbs[0]
    assert arb.book_stake_usd in {25.0, 50.0, 100.0}
    assert arb.exchange_side == "BUY_NO"
    assert arb.net_roi >= tmp_config.min_arb_net_roi
    assert arb.slippage_haircut_usd == pytest.approx(0.005 * arb.exchange_contracts)

    # NFL heavy favorite (p=0.80) must be blocked by Engine 2 even if mathematically profitable
    q_dk_nfl = q_dk.model_copy(
        update={
            "event_key": "nfl:2026-12-27:SF@KC",
            "outcome_entity_id": "SF",
            "league": League.NFL,
            "away_entity_id": "SF",
            "home_entity_id": "KC",
            "yes_ask": 0.80,
            "decimal_odds": 1.25,
            "american_odds": -400,
        }
    )
    q_k_nfl = q_kalshi.model_copy(
        update={
            "event_key": "nfl:2026-12-27:SF@KC",
            "outcome_entity_id": "SF",
            "league": League.NFL,
            "away_entity_id": "SF",
            "home_entity_id": "KC",
            "yes_bid": 0.85,
            "yes_ask": 0.86,
        }
    )
    nfl_pairs = match_quotes([q_dk_nfl], [q_k_nfl], hedge_mode=True)
    assert detect_book_exchange_arbs(nfl_pairs, config=tmp_config) == []


def test_engine3_entertainment_apr_gate_and_convergence_tagging(
    tmp_config: ArbConfig, base_utc: datetime
) -> None:
    # Case 1: 77-day Oscars (The Odyssey) with 2.0c gross dislocation (Kalshi 0.53 + PM NO 0.45)
    # Net spread after ~1.74c PM taker fee is ~0.26c -> ~1.2% APR -> REJECTED for hold-to-expiry!
    settle_77d = base_utc + timedelta(days=77)
    q_k_77 = VenueQuote(
        venue=Venue.KALSHI,
        event_key="oscars:2027:best_picture:odyssey",
        outcome_entity_id="odyssey",
        venue_market_id="KXOSCARPIC-27-ODY",
        venue_side_label="YES",
        yes_bid=0.52,
        yes_ask=0.53,
        yes_bid_size=500.0,
        yes_ask_size=500.0,
        series_ticker="KXOSCARPIC",
        category=MarketCategory.ENTERTAINMENT,
        league=League.OSCARS,
        start_time_utc=base_utc,
        settlement_time_utc=settle_77d,
    )
    q_pm_77 = VenueQuote(
        venue=Venue.POLYMARKET_US,
        event_key="oscars:2027:best_picture:odyssey",
        outcome_entity_id="odyssey",
        venue_market_id="tac-oscars-03-14-2027-bestpic-odysse",
        venue_side_label="YES",
        yes_bid=0.55,
        yes_ask=0.56,
        yes_bid_size=500.0,
        yes_ask_size=500.0,
        category=MarketCategory.ENTERTAINMENT,
        league=League.OSCARS,
        start_time_utc=base_utc,
        settlement_time_utc=settle_77d,
    )
    pairs_77 = match_quotes([q_k_77], [q_pm_77], hedge_mode=False)
    assert detect_entertainment_dislocations(pairs_77, config=tmp_config, now_utc=base_utc) == []

    # Case 2: 77-day Oscars with 3.0c gross dislocation + >=$100 depth -> ENTERTAINMENT_CONVERGENCE
    q_pm_conv = q_pm_77.model_copy(update={"yes_bid": 0.56, "yes_ask": 0.57})
    pairs_conv = match_quotes([q_k_77], [q_pm_conv], hedge_mode=False)
    sig_conv = detect_entertainment_dislocations(pairs_conv, config=tmp_config, now_utc=base_utc)
    assert len(sig_conv) == 1
    assert sig_conv[0].strategy == SignalStrategy.ENTERTAINMENT_CONVERGENCE
    assert sig_conv[0].requires_human_approval is True

    # Case 3: 14-day Oscars with 3.5c gross dislocation -> ~1.77c net -> ~46% APR -> APR_ARB
    settle_14d = base_utc + timedelta(days=14)
    q_k_14 = q_k_77.model_copy(
        update={"yes_bid": 0.505, "yes_ask": 0.515, "settlement_time_utc": settle_14d}
    )
    q_pm_14 = q_pm_77.model_copy(
        update={"yes_bid": 0.55, "yes_ask": 0.56, "settlement_time_utc": settle_14d}
    )
    pairs_14 = match_quotes([q_k_14], [q_pm_14], hedge_mode=False)
    sig_apr = detect_entertainment_dislocations(pairs_14, config=tmp_config, now_utc=base_utc)
    assert len(sig_apr) == 1
    assert sig_apr[0].strategy == SignalStrategy.ENTERTAINMENT_APR_ARB
    assert sig_apr[0].annualized_roc_apr >= 0.30

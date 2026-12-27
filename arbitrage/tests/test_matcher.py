"""Unit tests for team/award canonicalization, side-inversion guard, and settlement matrix."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from arbitrage.matcher import (
    canonicalize_entertainment_nominee,
    canonicalize_team,
    match_quotes,
)
from arbitrage.schemas import (
    League,
    MarketCategory,
    SettlementRuleCompat,
    Venue,
    VenueQuote,
)


def test_deterministic_team_canonicalization_across_venues() -> None:
    # NFL: Kalshi, Polymarket US slug tokens, Sportsbook full names
    assert canonicalize_team(League.NFL, "San Francisco 49ers") == "SF"
    assert canonicalize_team(League.NFL, "saners") == "SF"
    assert canonicalize_team(League.NFL, "bufbil") == "BUF"
    assert canonicalize_team(League.NFL, "chibea") == "CHI"
    assert canonicalize_team(League.NFL, "LA Rams") == "LAR"
    assert canonicalize_team(League.NFL, "Los Angeles R") == "LAR"
    assert canonicalize_team(League.NFL, "NOLA Saints") == "NO"
    assert canonicalize_team(League.NFL, "Kansas City Chiefs") == "KC"

    # NBA / MLB / NHL
    assert canonicalize_team(League.NBA, "Golden State Warriors") == "GSW"
    assert canonicalize_team(League.NBA, "Los Angeles L") == "LAL"
    assert canonicalize_team(League.MLB, "New York Yankees") == "NYY"
    assert canonicalize_team(League.NHL, "Vegas Golden Knights") == "VGK"

    # Entertainment
    assert canonicalize_entertainment_nominee("The Odyssey") == "odyssey"
    assert canonicalize_entertainment_nominee("odysse") == "odyssey"
    assert canonicalize_entertainment_nominee("ODY") == "odyssey"
    assert canonicalize_entertainment_nominee("youcan") == "you_can_see_everything"


def test_utc_midnight_rollover_matching_within_12h() -> None:
    t_kalshi = datetime(2026, 12, 27, 23, 30, tzinfo=UTC)
    t_pm = datetime(2026, 12, 28, 1, 30, tzinfo=UTC)  # Next UTC day, 2h apart

    q_k = VenueQuote(
        venue=Venue.KALSHI,
        event_key="nba:2026-12-27:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="KXNBAGAME-26DEC27BOSLAL-BOS",
        venue_side_label="YES",
        yes_bid=0.54,
        yes_ask=0.55,
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        start_time_utc=t_kalshi,
        settlement_time_utc=t_kalshi + timedelta(hours=3),
    )
    q_pm = VenueQuote(
        venue=Venue.POLYMARKET_US,
        event_key="nba:2026-12-28:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="aec-nba-bos-lal-2026-12-28",
        venue_side_label="LONG",
        yes_bid=0.54,
        yes_ask=0.55,
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        start_time_utc=t_pm,
        settlement_time_utc=t_pm + timedelta(hours=3),
    )

    pairs = match_quotes([q_k], [q_pm], hedge_mode=False)
    assert len(pairs) == 1
    assert pairs[0].side_orientation_verified is True
    assert pairs[0].settlement_compat == SettlementRuleCompat.VERIFIED_COMPATIBLE


def test_settlement_safety_matrix_blocks_and_warnings() -> None:
    now = datetime(2026, 12, 27, 21, 0, tzinfo=UTC)

    # 1. 3-way vs 2-way -> BLOCKED
    q_3way = VenueQuote(
        venue=Venue.DRAFTKINGS,
        event_key="nhl:2026-12-27:TOR@BOS",
        outcome_entity_id="TOR",
        venue_market_id="dk-3way",
        venue_side_label="ML_AWAY",
        yes_ask=0.45,
        decimal_odds=2.22,
        category=MarketCategory.SPORTS_ML,
        league=League.NHL,
        away_entity_id="TOR",
        home_entity_id="BOS",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=3),
        is_three_way=True,
    )
    q_kalshi_nhl = VenueQuote(
        venue=Venue.KALSHI,
        event_key="nhl:2026-12-27:TOR@BOS",
        outcome_entity_id="TOR",
        venue_market_id="KXNHLGAME-26DEC27TORBOS-TOR",
        venue_side_label="YES",
        yes_bid=0.44,
        yes_ask=0.46,
        category=MarketCategory.SPORTS_ML,
        league=League.NHL,
        away_entity_id="TOR",
        home_entity_id="BOS",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=3),
    )
    p_3way = match_quotes([q_3way], [q_kalshi_nhl], hedge_mode=True)
    assert len(p_3way) == 1
    assert p_3way[0].settlement_compat == SettlementRuleCompat.BLOCKED
    assert "THREE_WAY_VS_TWO_WAY" in p_3way[0].warning_codes

    # 2. NFL heavy favorite (p=0.80) across Kalshi <-> DraftKings -> NFL_TIE_HEAVY_FAV_ASYMMETRY
    q_dk_nfl = VenueQuote(
        venue=Venue.DRAFTKINGS,
        event_key="nfl:2026-12-27:SF@KC",
        outcome_entity_id="SF",
        venue_market_id="dk-nfl",
        venue_side_label="ML_AWAY",
        yes_ask=0.80,
        decimal_odds=1.25,
        category=MarketCategory.SPORTS_ML,
        league=League.NFL,
        away_entity_id="SF",
        home_entity_id="KC",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=4),
        is_regular_season=True,
    )
    q_k_nfl = VenueQuote(
        venue=Venue.KALSHI,
        event_key="nfl:2026-12-27:SF@KC",
        outcome_entity_id="SF",
        venue_market_id="KXNFLGAME-26DEC27SFKC-SF",
        venue_side_label="YES",
        yes_bid=0.81,
        yes_ask=0.82,
        category=MarketCategory.SPORTS_ML,
        league=League.NFL,
        away_entity_id="SF",
        home_entity_id="KC",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=4),
        is_regular_season=True,
    )
    p_nfl = match_quotes([q_dk_nfl], [q_k_nfl], hedge_mode=True)
    assert p_nfl[0].settlement_compat == SettlementRuleCompat.TIE_DIVERGENCE_WARNING
    assert "NFL_TIE_HEAVY_FAV_ASYMMETRY" in p_nfl[0].warning_codes

    # 3. MLB across Polymarket US <-> DraftKings -> RAINOUT_LFMP_WARNING
    q_dk_mlb = VenueQuote(
        venue=Venue.DRAFTKINGS,
        event_key="mlb:2026-07-04:NYY@BOS",
        outcome_entity_id="NYY",
        venue_market_id="dk-mlb",
        venue_side_label="ML_AWAY",
        yes_ask=0.55,
        decimal_odds=1.82,
        category=MarketCategory.SPORTS_ML,
        league=League.MLB,
        away_entity_id="NYY",
        home_entity_id="BOS",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=4),
    )
    q_pm_mlb = VenueQuote(
        venue=Venue.POLYMARKET_US,
        event_key="mlb:2026-07-04:NYY@BOS",
        outcome_entity_id="NYY",
        venue_market_id="aec-mlb-nyy-bos-2026-07-04",
        venue_side_label="LONG",
        yes_bid=0.55,
        yes_ask=0.56,
        category=MarketCategory.SPORTS_ML,
        league=League.MLB,
        away_entity_id="NYY",
        home_entity_id="BOS",
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=4),
    )
    p_mlb = match_quotes([q_dk_mlb], [q_pm_mlb], hedge_mode=True)
    assert p_mlb[0].settlement_compat == SettlementRuleCompat.RAINOUT_LFMP_WARNING
    assert "MLB_PM_LFMP_VS_BOOK_VOID" in p_mlb[0].warning_codes

    # 4. Ambiguous side orientation -> BLOCKED
    q_ambig = q_pm_mlb.model_copy(update={"raw_metadata": {"orientation_ambiguous": True}})
    p_ambig = match_quotes([q_dk_mlb], [q_ambig], hedge_mode=True)
    assert p_ambig[0].settlement_compat == SettlementRuleCompat.BLOCKED
    assert p_ambig[0].side_orientation_verified is False
    assert "SIDE_ORIENTATION_UNVERIFIED" in p_ambig[0].warning_codes


def test_oscars_nomination_never_matches_winner_and_dec31_fallback_allowed() -> None:
    from arbitrage.connectors.polymarket_us import PolymarketUSConnector

    pm = PolymarketUSConnector()
    nom_q = pm._parse_culture_quote(
        {
            "slug": "tac-oscars-nom-2027-01-31-bestpic-poslov",
            "question": "Oscar Nominee: Best Picture",
            "description": (
                "This market will settle to Yes if Possible Love is nominated for "
                "Best Picture at the 99th Academy Awards."
            ),
            "category": "culture",
            "gameStartTime": "2027-01-31T15:00:00Z",
        },
        League.OSCARS,
        bids=(),
        asks=(),
        bbo={"bestBid": {"value": "0.8200"}, "bestAsk": {"value": "0.8400"}},
    )
    assert nom_q is not None
    assert "best_picture_nom" in nom_q.event_key

    kalshi_win = VenueQuote(
        venue=Venue.KALSHI,
        event_key="oscars:2027:best_picture:possible_love",
        outcome_entity_id="possible_love",
        venue_market_id="KXOSCARPIC-27-POS",
        venue_side_label="YES",
        yes_bid=0.005,
        yes_ask=0.01,
        category=MarketCategory.ENTERTAINMENT,
        league=League.OSCARS,
        start_time_utc=datetime(2026, 12, 9, 23, 0, tzinfo=UTC),
        settlement_time_utc=datetime(2027, 12, 31, 15, 0, tzinfo=UTC),
    )
    # Nomination market MUST NOT match winner market
    assert match_quotes([kalshi_win], [nom_q], hedge_mode=False) == []

    # True winner pair: Kalshi Dec 31 fallback + PM US Mar 15 ceremony -> allowed with warning
    pm_win = VenueQuote(
        venue=Venue.POLYMARKET_US,
        event_key="oscars:2027:best_picture:possible_love",
        outcome_entity_id="possible_love",
        venue_market_id="tac-oscars-03-14-2027-bestpic-poslov",
        venue_side_label="YES",
        yes_bid=0.01,
        yes_ask=0.02,
        category=MarketCategory.ENTERTAINMENT,
        league=League.OSCARS,
        start_time_utc=datetime(2026, 12, 9, 23, 0, tzinfo=UTC),
        settlement_time_utc=datetime(2027, 3, 15, 3, 59, tzinfo=UTC),
    )
    pairs = match_quotes([kalshi_win], [pm_win], hedge_mode=False)
    assert len(pairs) == 1
    assert pairs[0].settlement_compat == SettlementRuleCompat.SOURCE_CUTOFF_WARNING
    assert pairs[0].event.settlement_time_utc == datetime(2027, 3, 15, 3, 59, tzinfo=UTC)

    # Cross-year expiry mismatch (2027 vs 2028) is STILL blocked
    pm_wrong_year = pm_win.model_copy(
        update={"settlement_time_utc": datetime(2028, 3, 15, 3, 59, tzinfo=UTC)}
    )
    blocked = match_quotes([kalshi_win], [pm_wrong_year], hedge_mode=False)
    assert blocked[0].settlement_compat == SettlementRuleCompat.BLOCKED
    assert "EXPIRY_MISMATCH" in blocked[0].warning_codes

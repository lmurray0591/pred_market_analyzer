"""Deterministic cross-platform market matcher & settlement-rule safety validator.

Design principles:
- Zero blind fuzzy matching for automated execution: complete deterministic alias tables for
  NFL (32), NBA (30), MLB (30), and NHL (32) teams plus award/nominee normalization.
- +/- 12-hour UTC start_time tolerance to handle West Coast night-game midnight rollovers.
- Explicit side-orientation verification invariant (prevents home/away hedge inversion).
- Settlement-rule safety matrix blocking 3-way vs 2-way, expiry mismatches, NFL heavy-favorite
  tie asymmetry, and MLB Polymarket-US LFMP vs sportsbook void divergence.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from arbitrage.schemas import (
    EXCHANGE_VENUES,
    CanonicalEvent,
    League,
    MarketCategory,
    MatchedMarketPair,
    SettlementRuleCompat,
    Venue,
    VenueQuote,
)

# ---------------------------------------------------------------------------
# Deterministic Team Alias Tables (NFL 32, NBA 30, MLB 30, NHL 32)
# ---------------------------------------------------------------------------

_NFL_TEAMS: dict[str, tuple[str, ...]] = {
    "ARI": ("ari", "arizona", "cardinals", "arizona cardinals", "aricar", "arz"),
    "ATL": ("atl", "atlanta", "falcons", "atlanta falcons", "atlfal"),
    "BAL": ("bal", "baltimore", "ravens", "baltimore ravens", "balrav"),
    "BUF": ("buf", "buffalo", "bills", "buffalo bills", "bufbil"),
    "CAR": ("car", "carolina", "panthers", "carolina panthers", "carpan"),
    "CHI": ("chi", "chicago", "bears", "chicago bears", "chibea"),
    "CIN": ("cin", "cincinnati", "bengals", "cincinnati bengals", "cinben"),
    "CLE": ("cle", "cleveland", "browns", "cleveland browns", "clebro"),
    "DAL": ("dal", "dallas", "cowboys", "dallas cowboys", "dalcow"),
    "DEN": ("den", "denver", "broncos", "denver broncos", "denbro"),
    "DET": ("det", "detroit", "lions", "detroit lions", "detlio"),
    "GB": ("gb", "gnb", "green bay", "packers", "green bay packers", "gbpac", "grepac"),
    "HOU": ("hou", "houston", "texans", "houston texans", "houtex"),
    "IND": ("ind", "indianapolis", "colts", "indianapolis colts", "indcol"),
    "JAX": ("jax", "jac", "jacksonville", "jaguars", "jacksonville jaguars", "jaxjag"),
    "KC": ("kc", "kan", "kansas city", "chiefs", "kansas city chiefs", "kanchi"),
    "LAC": (
        "lac",
        "la chargers",
        "los angeles chargers",
        "los angeles c",
        "chargers",
        "lacha",
    ),
    "LAR": (
        "lar",
        "la",
        "la rams",
        "los angeles rams",
        "los angeles r",
        "rams",
        "laram",
    ),
    "LV": ("lv", "lvr", "oak", "las vegas", "raiders", "las vegas raiders", "lvrai"),
    "MIA": ("mia", "miami", "dolphins", "miami dolphins", "miadol"),
    "MIN": ("min", "minnesota", "vikings", "minnesota vikings", "minvik"),
    "NE": ("ne", "nwe", "new england", "patriots", "new england patriots", "newpat", "nepat"),
    "NO": (
        "no",
        "nor",
        "nola",
        "new orleans",
        "saints",
        "new orleans saints",
        "nola saints",
        "nosai",
    ),
    "NYG": ("nyg", "new york giants", "ny giants", "giants", "nygia"),
    "NYJ": ("nyj", "new york jets", "ny jets", "jets", "nyjet"),
    "PHI": ("phi", "philadelphia", "eagles", "philadelphia eagles", "phieag"),
    "PIT": ("pit", "pittsburgh", "steelers", "pittsburgh steelers", "pitste"),
    "SEA": ("sea", "seattle", "seahawks", "seattle seahawks", "seasea"),
    "SF": (
        "sf",
        "sfo",
        "san francisco",
        "49ers",
        "san francisco 49ers",
        "saners",
        "niners",
    ),
    "TB": ("tb", "tam", "tampa bay", "buccaneers", "tampa bay buccaneers", "bucs", "tbbuc"),
    "TEN": ("ten", "tennessee", "titans", "tennessee titans", "tentit"),
    "WAS": (
        "was",
        "wsh",
        "washington",
        "commanders",
        "washington commanders",
        "wascom",
    ),
}

_NBA_TEAMS: dict[str, tuple[str, ...]] = {
    "ATL": ("atl", "atlanta", "hawks", "atlanta hawks"),
    "BOS": ("bos", "boston", "celtics", "boston celtics"),
    "BKN": ("bkn", "brk", "brooklyn", "nets", "brooklyn nets"),
    "CHA": ("cha", "cho", "charlotte", "hornets", "charlotte hornets"),
    "CHI": ("chi", "chicago", "bulls", "chicago bulls"),
    "CLE": ("cle", "cleveland", "cavaliers", "cavs", "cleveland cavaliers"),
    "DAL": ("dal", "dallas", "mavericks", "mavs", "dallas mavericks"),
    "DEN": ("den", "denver", "nuggets", "denver nuggets"),
    "DET": ("det", "detroit", "pistons", "detroit pistons"),
    "GSW": ("gsw", "gs", "golden state", "warriors", "golden state warriors"),
    "HOU": ("hou", "houston", "rockets", "houston rockets"),
    "IND": ("ind", "indiana", "pacers", "indiana pacers"),
    "LAC": ("lac", "la clippers", "los angeles clippers", "los angeles c", "clippers"),
    "LAL": ("lal", "la lakers", "los angeles lakers", "los angeles l", "lakers"),
    "MEM": ("mem", "memphis", "grizzlies", "memphis grizzlies"),
    "MIA": ("mia", "miami", "heat", "miami heat"),
    "MIL": ("mil", "milwaukee", "bucks", "milwaukee bucks"),
    "MIN": ("min", "minnesota", "timberwolves", "wolves", "minnesota timberwolves"),
    "NOP": ("nop", "no", "nola", "new orleans", "pelicans", "new orleans pelicans"),
    "NYK": ("nyk", "ny", "new york", "knicks", "new york knicks"),
    "OKC": ("okc", "oklahoma city", "thunder", "oklahoma city thunder"),
    "ORL": ("orl", "orlando", "magic", "orlando magic"),
    "PHI": ("phi", "philadelphia", "76ers", "sixers", "philadelphia 76ers"),
    "PHX": ("phx", "pho", "phoenix", "suns", "phoenix suns"),
    "POR": ("por", "portland", "trail blazers", "blazers", "portland trail blazers"),
    "SAC": ("sac", "sacramento", "kings", "sacramento kings"),
    "SAS": ("sas", "sa", "san antonio", "spurs", "san antonio spurs"),
    "TOR": ("tor", "toronto", "raptors", "toronto raptors"),
    "UTA": ("uta", "utah", "jazz", "utah jazz"),
    "WAS": ("was", "wsh", "washington", "wizards", "washington wizards"),
}

_MLB_TEAMS: dict[str, tuple[str, ...]] = {
    "ARI": ("ari", "az", "arizona", "diamondbacks", "dbacks", "arizona diamondbacks"),
    "ATL": ("atl", "atlanta", "braves", "atlanta braves"),
    "BAL": ("bal", "baltimore", "orioles", "baltimore orioles"),
    "BOS": ("bos", "boston", "red sox", "boston red sox"),
    "CHC": ("chc", "chicago cubs", "cubs"),
    "CWS": ("cws", "chw", "chicago white sox", "white sox"),
    "CIN": ("cin", "cincinnati", "reds", "cincinnati reds"),
    "CLE": ("cle", "cleveland", "guardians", "cleveland guardians"),
    "COL": ("col", "colorado", "rockies", "colorado rockies"),
    "DET": ("det", "detroit", "tigers", "detroit tigers"),
    "HOU": ("hou", "houston", "astros", "houston astros"),
    "KC": ("kc", "kcr", "kansas city", "royals", "kansas city royals"),
    "LAA": ("laa", "ana", "la angels", "los angeles angels", "angels"),
    "LAD": ("lad", "la dodgers", "los angeles dodgers", "dodgers"),
    "MIA": ("mia", "miami", "marlins", "miami marlins"),
    "MIL": ("mil", "milwaukee", "brewers", "milwaukee brewers"),
    "MIN": ("min", "minnesota", "twins", "minnesota twins"),
    "NYM": ("nym", "new york mets", "ny mets", "mets"),
    "NYY": ("nyy", "new york yankees", "ny yankees", "yankees"),
    "ATH": ("ath", "oak", "oakland", "athletics", "sacramento athletics", "oakland athletics"),
    "PHI": ("phi", "philadelphia", "phillies", "philadelphia phillies"),
    "PIT": ("pit", "pittsburgh", "pirates", "pittsburgh pirates"),
    "SD": ("sd", "sdp", "san diego", "padres", "san diego padres"),
    "SF": ("sf", "sfg", "san francisco", "giants", "san francisco giants"),
    "SEA": ("sea", "seattle", "mariners", "seattle mariners"),
    "STL": ("stl", "st louis", "st. louis", "cardinals", "st louis cardinals"),
    "TB": ("tb", "tbr", "tampa bay", "rays", "tampa bay rays"),
    "TEX": ("tex", "texas", "rangers", "texas rangers"),
    "TOR": ("tor", "toronto", "blue jays", "toronto blue jays"),
    "WSH": ("wsh", "was", "washington", "nationals", "washington nationals"),
}

_NHL_TEAMS: dict[str, tuple[str, ...]] = {
    "ANA": ("ana", "anaheim", "ducks", "anaheim ducks"),
    "BOS": ("bos", "boston", "bruins", "boston bruins"),
    "BUF": ("buf", "buffalo", "sabres", "buffalo sabres"),
    "CGY": ("cgy", "cal", "calgary", "flames", "calgary flames"),
    "CAR": ("car", "carolina", "hurricanes", "carolina hurricanes"),
    "CHI": ("chi", "chicago", "blackhawks", "chicago blackhawks"),
    "COL": ("col", "colorado", "avalanche", "colorado avalanche"),
    "CBJ": ("cbj", "columbus", "blue jackets", "columbus blue jackets"),
    "DAL": ("dal", "dallas", "stars", "dallas stars"),
    "DET": ("det", "detroit", "red wings", "detroit red wings"),
    "EDM": ("edm", "edmonton", "oilers", "edmonton oilers"),
    "FLA": ("fla", "florida", "panthers", "florida panthers"),
    "LAK": ("lak", "la", "la kings", "los angeles kings", "los angeles", "kings"),
    "MIN": ("min", "minnesota", "wild", "minnesota wild"),
    "MTL": ("mtl", "mon", "montreal", "canadiens", "montreal canadiens"),
    "NSH": ("nsh", "nas", "nashville", "predators", "nashville predators"),
    "NJD": ("njd", "nj", "new jersey", "devils", "new jersey devils"),
    "NYI": ("nyi", "new york islanders", "ny islanders", "islanders"),
    "NYR": ("nyr", "new york rangers", "ny rangers", "rangers"),
    "OTT": ("ott", "ottawa", "senators", "ottawa senators"),
    "PHI": ("phi", "philadelphia", "flyers", "philadelphia flyers"),
    "PIT": ("pit", "pittsburgh", "penguins", "pittsburgh penguins"),
    "SJS": ("sjs", "sj", "san jose", "sharks", "san jose sharks"),
    "SEA": ("sea", "seattle", "kraken", "seattle kraken"),
    "STL": ("stl", "st louis", "st. louis", "blues", "st louis blues"),
    "TBL": ("tbl", "tb", "tampa bay", "lightning", "tampa bay lightning"),
    "TOR": ("tor", "toronto", "maple leafs", "leafs", "toronto maple leafs"),
    "UTA": ("uta", "utah", "utah hockey club", "utah mammoth", "mammoth"),
    "VAN": ("van", "vancouver", "canucks", "vancouver canucks"),
    "VGK": ("vgk", "las", "vegas", "golden knights", "vegas golden knights"),
    "WSH": ("wsh", "was", "washington", "capitals", "washington capitals"),
    "WPG": ("wpg", "win", "winnipeg", "jets", "winnipeg jets"),
}


def _normalize_token(raw: str) -> str:
    cleaned = raw.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_lookup(table: dict[str, tuple[str, ...]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in table.items():
        lookup[_normalize_token(canonical)] = canonical
        for alias in aliases:
            lookup[_normalize_token(alias)] = canonical
    return lookup


TEAM_LOOKUP_BY_LEAGUE: dict[League, dict[str, str]] = {
    League.NFL: _build_lookup(_NFL_TEAMS),
    League.NBA: _build_lookup(_NBA_TEAMS),
    League.MLB: _build_lookup(_MLB_TEAMS),
    League.NHL: _build_lookup(_NHL_TEAMS),
}


def canonicalize_team(league: League, raw_name: str) -> str | None:
    """Return canonical team code (e.g. 'SF', 'KC') for `league`, or None if unrecognized."""
    lookup = TEAM_LOOKUP_BY_LEAGUE.get(league)
    if not lookup or not raw_name:
        return None
    norm = _normalize_token(raw_name)
    if norm in lookup:
        return lookup[norm]
    # Try compact alphanumeric token (e.g., "san-francisco-49ers" -> "san francisco 49ers")
    compact = norm.replace(" ", "")
    return lookup.get(compact)


# ---------------------------------------------------------------------------
# Entertainment Award & Nominee Canonicalizer
# ---------------------------------------------------------------------------

AWARD_SHOW_ALIASES: dict[str, League] = {
    "oscars": League.OSCARS,
    "oscar": League.OSCARS,
    "academy awards": League.OSCARS,
    "99th academy awards": League.OSCARS,
    "98th academy awards": League.OSCARS,
    "grammys": League.GRAMMYS,
    "grammy": League.GRAMMYS,
    "grammy awards": League.GRAMMYS,
    "box office": League.BOX_OFFICE,
    "domestic box office": League.BOX_OFFICE,
}

ENTERTAINMENT_CATEGORY_ALIASES: dict[str, str] = {
    "best picture": "best_picture",
    "bestpic": "best_picture",
    "oscarpic": "best_picture",
    "kxoscarpic": "best_picture",
    "best actor": "best_actor",
    "oscaract": "best_actor",
    "kxoscaract": "best_actor",
    "best actress": "best_actress",
    "oscaractress": "best_actress",
    "kxoscaractress": "best_actress",
    "album of the year": "aoty",
    "aoty": "aoty",
    "grammyaoty": "aoty",
    "kxgrammyaoty": "aoty",
    "best new artist": "bna",
    "bna": "bna",
    "grammybna": "bna",
    "kxgrammybna": "bna",
}

# Known cross-venue slug abbreviations -> canonical nominee ID
ENTERTAINMENT_NOMINEE_ALIASES: dict[str, str] = {
    "ody": "odyssey",
    "odysse": "odyssey",
    "odyssey": "odyssey",
    "the odyssey": "odyssey",
    "you": "you_can_see_everything",
    "youcan": "you_can_see_everything",
    "you can see everything": "you_can_see_everything",
    "joseph": "josephine",
    "josephine": "josephine",
    "dune 3": "dune_part_three",
    "dune part three": "dune_part_three",
    "dune part 3": "dune_part_three",
    "dunepartthree": "dune_part_three",
    "possible love": "possible_love",
    "poslov": "possible_love",
}


def canonicalize_entertainment_category(raw: str) -> str:
    norm = _normalize_token(raw)
    if norm in ENTERTAINMENT_CATEGORY_ALIASES:
        return ENTERTAINMENT_CATEGORY_ALIASES[norm]
    return norm.replace(" ", "_") or "unknown"


def canonicalize_entertainment_nominee(raw: str) -> str:
    """Normalize an entertainment nominee/film/album into a deterministic slug."""
    norm = _normalize_token(raw)
    if norm in ENTERTAINMENT_NOMINEE_ALIASES:
        return ENTERTAINMENT_NOMINEE_ALIASES[norm]
    if norm.startswith("the "):
        stripped = norm[4:].strip()
        if stripped in ENTERTAINMENT_NOMINEE_ALIASES:
            return ENTERTAINMENT_NOMINEE_ALIASES[stripped]
        norm = stripped
    compact = norm.replace(" ", "")
    if compact in ENTERTAINMENT_NOMINEE_ALIASES:
        return ENTERTAINMENT_NOMINEE_ALIASES[compact]
    return norm.replace(" ", "_")


def build_sports_event_key(
    league: League,
    away_entity_id: str,
    home_entity_id: str,
    start_time_utc: datetime,
) -> str:
    date_str = start_time_utc.astimezone(UTC).strftime("%Y-%m-%d")
    return f"{league.value}:{date_str}:{away_entity_id}@{home_entity_id}"


def build_futures_event_key(league: League, season_year: int, outcome_entity_id: str) -> str:
    return f"{league.value}:futures:{season_year}:{outcome_entity_id}"


def build_entertainment_event_key(
    league: League,
    ceremony_year: int,
    category_slug: str,
    nominee_id: str,
) -> str:
    return f"{league.value}:{ceremony_year}:{category_slug}:{nominee_id}"


# ---------------------------------------------------------------------------
# Settlement-Rule Safety Matrix & Cross-Venue Matching
# ---------------------------------------------------------------------------

SPORTS_ML_MAX_EXPIRY_DIFF = timedelta(hours=24)
FUTURES_ENT_MAX_EXPIRY_DIFF = timedelta(days=7)
GAME_START_MATCH_WINDOW = timedelta(hours=12)


def _reference_prob(q: VenueQuote) -> float | None:
    if q.yes_ask is not None:
        return q.yes_ask
    if q.yes_bid is not None:
        return q.yes_bid
    if q.decimal_odds is not None and q.decimal_odds > 1.0:
        return 1.0 / q.decimal_odds
    return None


def _is_year_end_fallback(dt: datetime) -> bool:
    """Detect Kalshi end-of-year fallback expiry (Dec 31 of ceremony year)."""
    utc_dt = dt.astimezone(UTC)
    return utc_dt.month == 12 and utc_dt.day == 31


def evaluate_settlement_compatibility(
    leg_a: VenueQuote,
    leg_b: VenueQuote,
    *,
    side_orientation_verified: bool,
) -> tuple[SettlementRuleCompat, tuple[str, ...]]:
    """Evaluate the Stage 3 Settlement-Rule Safety Matrix for a matched pair."""
    if leg_a.is_three_way or leg_b.is_three_way:
        return SettlementRuleCompat.BLOCKED, ("THREE_WAY_VS_TWO_WAY",)

    if not side_orientation_verified:
        return SettlementRuleCompat.BLOCKED, ("SIDE_ORIENTATION_UNVERIFIED",)

    # Resolution deadline check (when both legs provide settlement_time_utc)
    if leg_a.settlement_time_utc is not None and leg_b.settlement_time_utc is not None:
        dt_a = leg_a.settlement_time_utc.astimezone(UTC)
        dt_b = leg_b.settlement_time_utc.astimezone(UTC)
        diff = abs(dt_a - dt_b)
        max_diff = (
            SPORTS_ML_MAX_EXPIRY_DIFF
            if leg_a.category == MarketCategory.SPORTS_ML
            else FUTURES_ENT_MAX_EXPIRY_DIFF
        )
        same_year_ent_fallback = (
            leg_a.category == MarketCategory.ENTERTAINMENT
            and dt_a.year == dt_b.year
            and (_is_year_end_fallback(dt_a) or _is_year_end_fallback(dt_b))
        )
        if diff > max_diff and not same_year_ent_fallback:
            return SettlementRuleCompat.BLOCKED, ("EXPIRY_MISMATCH",)

    venues = {leg_a.venue, leg_b.venue}
    has_exchange = bool(venues & EXCHANGE_VENUES)
    has_book = bool(venues - EXCHANGE_VENUES)

    # Entertainment across Kalshi <-> Polymarket US
    if leg_a.category == MarketCategory.ENTERTAINMENT:
        return (
            SettlementRuleCompat.SOURCE_CUTOFF_WARNING,
            ("ENT_VERIFY_SOURCE_AND_DEAD_HEAT",),
        )

    # MLB single-game across Polymarket US <-> Sportsbook (LFMP vs Void)
    if (
        leg_a.category == MarketCategory.SPORTS_ML
        and leg_a.league == League.MLB
        and Venue.POLYMARKET_US in venues
        and has_book
    ):
        return (
            SettlementRuleCompat.RAINOUT_LFMP_WARNING,
            ("MLB_PM_LFMP_VS_BOOK_VOID",),
        )

    # Regular-season NFL across Exchange <-> Sportsbook (Kalshi/PM $0.50 tie vs Book push/void)
    if (
        leg_a.category == MarketCategory.SPORTS_ML
        and leg_a.league == League.NFL
        and leg_a.is_regular_season
        and leg_b.is_regular_season
        and has_exchange
        and has_book
    ):
        probs = [p for p in (_reference_prob(leg_a), _reference_prob(leg_b)) if p is not None]
        if any(p > 0.70 or p < 0.30 for p in probs):
            return (
                SettlementRuleCompat.TIE_DIVERGENCE_WARNING,
                ("NFL_TIE_HEAVY_FAV_ASYMMETRY",),
            )
        return (
            SettlementRuleCompat.TIE_DIVERGENCE_WARNING,
            ("NFL_TIE_MINOR_ASYMMETRY",),
        )

    return SettlementRuleCompat.VERIFIED_COMPATIBLE, ()


def _same_sports_game_within_window(q_a: VenueQuote, q_b: VenueQuote) -> bool:
    if q_a.league != q_b.league or q_a.category != q_b.category:
        return False
    if q_a.event_key == q_b.event_key:
        return True
    if (
        q_a.category == MarketCategory.SPORTS_ML
        and q_a.away_entity_id
        and q_a.home_entity_id
        and q_a.away_entity_id == q_b.away_entity_id
        and q_a.home_entity_id == q_b.home_entity_id
        and q_a.start_time_utc is not None
        and q_b.start_time_utc is not None
    ):
        return abs(q_a.start_time_utc - q_b.start_time_utc) <= GAME_START_MATCH_WINDOW
    return False


def _verify_side_orientation(
    leg_a: VenueQuote,
    leg_b: VenueQuote,
    *,
    require_hedge: bool,
) -> tuple[bool, bool, bool]:
    """Return `(verified, leg_a_buys_outcome_yes, leg_b_buys_outcome_yes)`."""
    if leg_a.raw_metadata.get("orientation_ambiguous") or leg_b.raw_metadata.get(
        "orientation_ambiguous"
    ):
        return False, True, False

    # Verify Polymarket US long/short side against away/home entities when metadata exists
    for leg in (leg_a, leg_b):
        if (
            leg.venue == Venue.POLYMARKET_US
            and leg.category == MarketCategory.SPORTS_ML
            and leg.away_entity_id
            and leg.home_entity_id
            and leg.outcome_entity_id not in {leg.away_entity_id, leg.home_entity_id}
        ):
            return False, True, False

    same_outcome = leg_a.outcome_entity_id == leg_b.outcome_entity_id
    if same_outcome:
        # Leg A buys outcome YES; for a hedge, Leg B buys outcome NO (1 - YES).
        return True, True, (not require_hedge)

    # Opposite teams in a verified 2-way game -> both buying YES on their respective team is a hedge
    if (
        leg_a.category == MarketCategory.SPORTS_ML
        and leg_a.away_entity_id
        and leg_a.home_entity_id
        and {leg_a.outcome_entity_id, leg_b.outcome_entity_id}
        == {leg_a.away_entity_id, leg_a.home_entity_id}
    ):
        return True, True, True

    return False, True, False


def _make_pair_id(event_key: str, leg_a: VenueQuote, leg_b: VenueQuote) -> str:
    raw = (
        f"{event_key}|{leg_a.venue.value}:{leg_a.venue_market_id}:{leg_a.outcome_entity_id}|"
        f"{leg_b.venue.value}:{leg_b.venue_market_id}:{leg_b.outcome_entity_id}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"pair-{digest}"


def match_quotes(
    quotes_a: Sequence[VenueQuote],
    quotes_b: Sequence[VenueQuote],
    *,
    hedge_mode: bool = False,
) -> list[MatchedMarketPair]:
    """Match quotes across two venues with deterministic keys, orientation proof & rule checks.

    - When `hedge_mode=False` (default): matches quotes on the **same** `outcome_entity_id`
      (e.g. Kalshi SF YES <-> PM US SF YES, or Kalshi Odyssey YES <-> PM US Odyssey YES).
    - When `hedge_mode=True`: matches either the same `outcome_entity_id` (YES vs NO) OR
      opposite teams in a 2-way sports game (Book Team A ML <-> Exchange Team B YES).
    """
    pairs: list[MatchedMarketPair] = []
    seen_ids: set[str] = set()
    now = datetime.now(UTC)

    for q_a in quotes_a:
        for q_b in quotes_b:
            if q_a.venue == q_b.venue:
                continue
            if not _same_sports_game_within_window(q_a, q_b):
                continue

            same_outcome = q_a.outcome_entity_id == q_b.outcome_entity_id
            opposite_team = (
                q_a.category == MarketCategory.SPORTS_ML
                and q_a.away_entity_id is not None
                and q_a.home_entity_id is not None
                and {q_a.outcome_entity_id, q_b.outcome_entity_id}
                == {q_a.away_entity_id, q_a.home_entity_id}
            )
            if not same_outcome and not (hedge_mode and opposite_team):
                continue

            verified, a_yes, b_yes = _verify_side_orientation(q_a, q_b, require_hedge=hedge_mode)
            compat, warnings = evaluate_settlement_compatibility(
                q_a, q_b, side_orientation_verified=verified
            )
            start_dt = q_a.start_time_utc or q_b.start_time_utc or now
            if (
                q_a.category == MarketCategory.ENTERTAINMENT
                and q_a.settlement_time_utc is not None
                and q_b.settlement_time_utc is not None
                and q_a.settlement_time_utc.astimezone(UTC).year
                == q_b.settlement_time_utc.astimezone(UTC).year
            ):
                settle_dt = min(
                    q_a.settlement_time_utc.astimezone(UTC),
                    q_b.settlement_time_utc.astimezone(UTC),
                )
            else:
                settle_dt = (
                    q_a.settlement_time_utc
                    or q_b.settlement_time_utc
                    or (start_dt + timedelta(hours=4))
                )
            canonical_key = q_a.event_key
            event = CanonicalEvent(
                event_key=canonical_key,
                category=q_a.category,
                league=q_a.league,
                start_time_utc=start_dt,
                settlement_time_utc=settle_dt,
                home_entity_id=q_a.home_entity_id or q_b.home_entity_id,
                away_entity_id=q_a.away_entity_id or q_b.away_entity_id,
                outcome_entity_id=q_a.outcome_entity_id,
                display_name=q_a.display_name or q_b.display_name or canonical_key,
                is_regular_season=q_a.is_regular_season and q_b.is_regular_season,
            )
            pair_id = _make_pair_id(canonical_key, q_a, q_b)
            if pair_id in seen_ids:
                continue
            seen_ids.add(pair_id)

            pairs.append(
                MatchedMarketPair(
                    pair_id=pair_id,
                    event=event,
                    leg_a=q_a,
                    leg_b=q_b,
                    leg_a_buys_outcome_yes=a_yes,
                    leg_b_buys_outcome_yes=b_yes,
                    settlement_compat=compat,
                    warning_codes=warnings,
                    matched_at_utc=now,
                    side_orientation_verified=verified,
                )
            )
    return pairs

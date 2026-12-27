"""Sportsbook & Sharp Oracle connectors (The Odds API + SharpAPI Free).

Zero-synthetic-data invariant:
- When `THE_ODDS_API_KEY` or `SHARPAPI_KEY` is unset, connectors cleanly report unconfigured
  and return empty lists — never fabricating fake live sportsbook odds.
- The Odds API enforces a persistent SQLite credit-budget guard (`api_credit_usage`) to protect
  the $0/mo 500-credit monthly quota.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx

from arbitrage.config import ArbConfig
from arbitrage.connectors.base import AsyncTokenBucket, VenueConnector, request_with_retry
from arbitrage.fees import (
    american_to_decimal,
    blend_sharp_consensus,
    decimal_to_american,
    decimal_to_implied_prob,
    multiplicative_devig,
    power_devig,
)
from arbitrage.matcher import build_sports_event_key, canonicalize_team
from arbitrage.schemas import (
    SHARP_BOOK_VENUES,
    AuthStatus,
    League,
    MarketCategory,
    Venue,
    VenueQuote,
)

logger = logging.getLogger(__name__)


class CreditBudgetExhausted(RuntimeError):
    """Raised when The Odds API daily or monthly credit cap would be exceeded."""


ODDS_API_SPORT_KEYS: dict[League, str] = {
    League.NFL: "americanfootball_nfl",
    League.NBA: "basketball_nba",
    League.NHL: "icehockey_nhl",
    League.MLB: "baseball_mlb",
}

BOOKMAKER_KEY_TO_VENUE: dict[str, Venue] = {
    "pinnacle": Venue.PINNACLE,
    "circa": Venue.CIRCA,
    "draftkings": Venue.DRAFTKINGS,
    "fanduel": Venue.FANDUEL,
    "betmgm": Venue.BETMGM,
}


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class CreditBudgetTracker:
    """SQLite-backed credit-usage tracker for The Odds API free tier (500 credits/mo)."""

    def __init__(
        self,
        db_path: Path,
        *,
        max_monthly_credits: int = 450,
        daily_credit_budget: int = 15,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_monthly_credits = int(max_monthly_credits)
        self.daily_credit_budget = int(daily_credit_budget)
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_credit_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    credits_used INTEGER NOT NULL,
                    credits_remaining INTEGER,
                    recorded_at_utc TEXT NOT NULL
                )
                """
            )

    def get_usage_summary(self, provider: str = "the_odds_api") -> tuple[int, int, int | None]:
        """Return `(used_today, used_this_month, last_reported_remaining)`."""
        now = datetime.now(UTC)
        day_prefix = now.strftime("%Y-%m-%d")
        month_prefix = now.strftime("%Y-%m")
        with self._connect() as conn:
            row_day = conn.execute(
                "SELECT COALESCE(SUM(credits_used), 0) FROM api_credit_usage "
                "WHERE provider = ? AND recorded_at_utc LIKE ?",
                (provider, f"{day_prefix}%"),
            ).fetchone()
            row_month = conn.execute(
                "SELECT COALESCE(SUM(credits_used), 0) FROM api_credit_usage "
                "WHERE provider = ? AND recorded_at_utc LIKE ?",
                (provider, f"{month_prefix}%"),
            ).fetchone()
            row_last = conn.execute(
                "SELECT credits_remaining FROM api_credit_usage "
                "WHERE provider = ? AND credits_remaining IS NOT NULL "
                "ORDER BY id DESC LIMIT 1",
                (provider,),
            ).fetchone()
        used_today = int(row_day[0]) if row_day else 0
        used_month = int(row_month[0]) if row_month else 0
        last_rem = int(row_last[0]) if row_last and row_last[0] is not None else None
        return used_today, used_month, last_rem

    def assert_within_budget(self, estimated_cost: int = 2, provider: str = "the_odds_api") -> None:
        used_today, used_month, last_rem = self.get_usage_summary(provider)
        if used_today + estimated_cost > self.daily_credit_budget:
            raise CreditBudgetExhausted(
                "The Odds API daily credit budget reached "
                f"({used_today}/{self.daily_credit_budget})"
            )
        if used_month + estimated_cost > self.max_monthly_credits:
            raise CreditBudgetExhausted(
                f"The Odds API monthly credit cap reached ({used_month}/{self.max_monthly_credits})"
            )
        if last_rem is not None and last_rem < max(estimated_cost, 500 - self.max_monthly_credits):
            raise CreditBudgetExhausted(
                f"The Odds API remaining credits ({last_rem}) below reserved CLV buffer"
            )

    def record_call(
        self,
        *,
        provider: str,
        endpoint: str,
        credits_used: int,
        credits_remaining: int | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_credit_usage
                (provider, endpoint, credits_used, credits_remaining, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    endpoint,
                    int(credits_used),
                    int(credits_remaining) if credits_remaining is not None else None,
                    datetime.now(UTC).isoformat(),
                ),
            )


class TheOddsAPIConnector(VenueConnector):
    """The Odds API v4 connector with persistent SQLite credit-budget enforcement."""

    venue_name = "odds_api"

    def __init__(
        self,
        config: ArbConfig | None = None,
        api_key: str | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        credit_tracker: CreditBudgetTracker | None = None,
        http_timeout: float = 12.0,
    ) -> None:
        self.config = config or ArbConfig.from_env()
        self.api_key = (
            api_key if api_key is not None else os.environ.get("THE_ODDS_API_KEY", "").strip()
        )
        self._external_client = http_client
        self._managed_client: httpx.AsyncClient | None = None
        self.http_timeout = float(http_timeout)
        self.credit_tracker = credit_tracker or CreditBudgetTracker(
            self.config.db_path,
            max_monthly_credits=self.config.odds_api_max_monthly_credits,
            daily_credit_budget=self.config.odds_api_daily_credit_budget,
        )
        self._rate_limiter = AsyncTokenBucket(rate_per_sec=2.0, burst=2.0)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._managed_client is None or self._managed_client.is_closed:
            self._managed_client = httpx.AsyncClient(
                base_url=self.config.the_odds_api_base_url.rstrip("/"),
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1"},
            )
        return self._managed_client

    async def connect(self) -> None:
        self._get_client()

    async def disconnect(self) -> None:
        if self._managed_client is not None and not self._managed_client.is_closed:
            await self._managed_client.aclose()
            self._managed_client = None

    async def verify_auth(self) -> AuthStatus:
        """0-credit connectivity & remaining-credit check via `GET /sports`."""
        if not self.is_configured:
            return AuthStatus(
                venue=self.venue_name,
                configured=False,
                authenticated=False,
                ok=True,
                message="THE_ODDS_API_KEY not set (optional; skipped gracefully)",
            )
        try:
            resp = await request_with_retry(
                self._get_client(),
                "GET",
                "/sports",
                rate_limiter=self._rate_limiter,
                params={"apiKey": self.api_key},
            )
            resp.raise_for_status()
            rem_raw = resp.headers.get("x-requests-remaining")
            rem = int(float(rem_raw)) if rem_raw is not None else None
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=True,
                ok=True,
                credits_remaining=rem,
                message=f"Connected; credits_remaining={rem}",
            )
        except Exception as exc:
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=False,
                ok=False,
                message=f"The Odds API check failed: {exc}",
            )

    def _parse_odds_response(
        self, events: list[dict[str, Any]], league: League
    ) -> list[VenueQuote]:
        quotes: list[VenueQuote] = []
        now = datetime.now(UTC)

        for ev in events:
            home_id = canonicalize_team(league, str(ev.get("home_team") or ""))
            away_id = canonicalize_team(league, str(ev.get("away_team") or ""))
            if not home_id or not away_id or home_id == away_id:
                continue
            start_dt = _parse_iso_utc(ev.get("commence_time")) or now
            settle_dt = start_dt + timedelta(hours=4)
            event_key = build_sports_event_key(league, away_id, home_id, start_dt)
            event_id = str(ev.get("id") or event_key)

            for bm in ev.get("bookmakers", []) or []:
                venue = BOOKMAKER_KEY_TO_VENUE.get(str(bm.get("key", "")).lower())
                if venue is None:
                    continue
                for mkt in bm.get("markets", []) or []:
                    mkt_key = str(mkt.get("key", "")).lower()
                    if mkt_key not in {"h2h", "h2h_3_way"}:
                        continue
                    is_three_way = mkt_key == "h2h_3_way" or len(mkt.get("outcomes", [])) > 2
                    for outcome in mkt.get("outcomes", []) or []:
                        team_id = canonicalize_team(league, str(outcome.get("name") or ""))
                        if team_id not in {away_id, home_id}:
                            continue
                        dec = float(outcome.get("price", 0.0))
                        if dec <= 1.0:
                            continue
                        implied = min(max(decimal_to_implied_prob(dec), 0.0001), 0.9999)
                        side_label = "ML_AWAY" if team_id == away_id else "ML_HOME"
                        quotes.append(
                            VenueQuote(
                                venue=venue,
                                event_key=event_key,
                                outcome_entity_id=team_id,
                                venue_market_id=f"{event_id}:{bm['key']}:{team_id}",
                                venue_side_label=side_label,
                                yes_ask=round(implied, 4),
                                yes_ask_size=1000.0,
                                american_odds=decimal_to_american(dec),
                                decimal_odds=dec,
                                category=MarketCategory.SPORTS_ML,
                                league=league,
                                home_entity_id=home_id,
                                away_entity_id=away_id,
                                display_name=f"{away_id} @ {home_id} ({outcome.get('name')} ML)",
                                start_time_utc=start_dt,
                                settlement_time_utc=settle_dt,
                                is_three_way=is_three_way,
                                raw_metadata={"odds_api_event_id": event_id},
                            )
                        )
        return quotes

    async def fetch_quotes(
        self,
        leagues: Sequence[League],
        *,
        include_orderbook: bool = False,
        enforce_budget: bool = True,
    ) -> list[VenueQuote]:
        """Fetch live sportsbook odds from The Odds API if key is set and budget allows."""
        _ = include_orderbook
        if not self.is_configured:
            return []

        quotes: list[VenueQuote] = []
        for league in leagues:
            sport_key = ODDS_API_SPORT_KEYS.get(league)
            if not sport_key:
                continue
            if enforce_budget:
                self.credit_tracker.assert_within_budget(estimated_cost=2)

            endpoint = f"/sports/{sport_key}/odds"
            resp = await request_with_retry(
                self._get_client(),
                "GET",
                endpoint,
                rate_limiter=self._rate_limiter,
                params={
                    "apiKey": self.api_key,
                    "regions": "us,eu",
                    "markets": "h2h",
                    "bookmakers": "pinnacle,circa,draftkings,fanduel,betmgm",
                    "oddsFormat": "decimal",
                },
            )
            resp.raise_for_status()
            rem_raw = resp.headers.get("x-requests-remaining")
            last_cost_raw = resp.headers.get("x-requests-last")
            credits_rem = int(float(rem_raw)) if rem_raw is not None else None
            credits_cost = int(float(last_cost_raw)) if last_cost_raw is not None else 2
            self.credit_tracker.record_call(
                provider="the_odds_api",
                endpoint=endpoint,
                credits_used=credits_cost,
                credits_remaining=credits_rem,
            )
            events = resp.json()
            if isinstance(events, list):
                quotes.extend(self._parse_odds_response(events, league))

        return quotes


class SharpAPIConnector(VenueConnector):
    """SharpAPI Free tier connector (12 req/min, 60s delay, DraftKings + FanDuel)."""

    venue_name = "sharpapi"

    def __init__(
        self,
        config: ArbConfig | None = None,
        api_key: str | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        http_timeout: float = 12.0,
    ) -> None:
        self.config = config or ArbConfig.from_env()
        self.api_key = (
            api_key if api_key is not None else os.environ.get("SHARPAPI_KEY", "").strip()
        )
        self._external_client = http_client
        self._managed_client: httpx.AsyncClient | None = None
        self.http_timeout = float(http_timeout)
        # <= 10 req/min headroom under 12 req/min free tier
        self._rate_limiter = AsyncTokenBucket(rate_per_sec=10.0 / 60.0, burst=2.0)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._managed_client is None or self._managed_client.is_closed:
            self._managed_client = httpx.AsyncClient(
                base_url=self.config.sharpapi_base_url.rstrip("/"),
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1", "X-API-Key": self.api_key},
            )
        return self._managed_client

    async def connect(self) -> None:
        self._get_client()

    async def disconnect(self) -> None:
        if self._managed_client is not None and not self._managed_client.is_closed:
            await self._managed_client.aclose()
            self._managed_client = None

    async def verify_auth(self) -> AuthStatus:
        if not self.is_configured:
            return AuthStatus(
                venue=self.venue_name,
                configured=False,
                authenticated=False,
                ok=True,
                message="SHARPAPI_KEY not set (optional; skipped gracefully)",
            )
        try:
            resp = await request_with_retry(
                self._get_client(),
                "GET",
                "/sports",
                rate_limiter=self._rate_limiter,
            )
            ok = resp.status_code == 200
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=ok,
                ok=ok,
                message="Connected" if ok else f"SharpAPI returned HTTP {resp.status_code}",
            )
        except Exception as exc:
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=False,
                ok=False,
                message=f"SharpAPI check failed: {exc}",
            )

    async def fetch_quotes(
        self,
        leagues: Sequence[League],
        *,
        include_orderbook: bool = False,
    ) -> list[VenueQuote]:
        """Fetch 60s-delayed DraftKings/FanDuel moneylines from SharpAPI Free tier."""
        _ = include_orderbook
        if not self.is_configured:
            return []

        quotes: list[VenueQuote] = []
        now = datetime.now(UTC)

        for league in leagues:
            if league not in {League.NFL, League.NBA, League.NHL, League.MLB}:
                continue
            resp = await request_with_retry(
                self._get_client(),
                "GET",
                "/odds",
                rate_limiter=self._rate_limiter,
                params={"league": league.value, "market": "moneyline"},
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            items = data.get("data", data) if isinstance(data, dict) else data
            if not isinstance(items, list):
                continue

            for item in items:
                venue = BOOKMAKER_KEY_TO_VENUE.get(str(item.get("sportsbook", "")).lower())
                if venue is None:
                    continue
                home_id = canonicalize_team(league, str(item.get("home_team") or ""))
                away_id = canonicalize_team(league, str(item.get("away_team") or ""))
                team_id = canonicalize_team(league, str(item.get("selection") or ""))
                if not (home_id and away_id and team_id) or team_id not in {home_id, away_id}:
                    continue

                dec = item.get("decimal_odds")
                amer = item.get("american_odds")
                if dec is None and amer is not None:
                    dec = american_to_decimal(int(amer))
                if dec is None or float(dec) <= 1.0:
                    continue
                dec_f = float(dec)
                amer_i = int(amer) if amer is not None else decimal_to_american(dec_f)
                start_dt = _parse_iso_utc(item.get("start_time")) or now
                event_key = build_sports_event_key(league, away_id, home_id, start_dt)
                implied = min(max(decimal_to_implied_prob(dec_f), 0.0001), 0.9999)

                quotes.append(
                    VenueQuote(
                        venue=venue,
                        event_key=event_key,
                        outcome_entity_id=team_id,
                        venue_market_id=f"sharpapi:{event_key}:{venue.value}:{team_id}",
                        venue_side_label="ML_AWAY" if team_id == away_id else "ML_HOME",
                        yes_ask=round(implied, 4),
                        yes_ask_size=1000.0,
                        american_odds=amer_i,
                        decimal_odds=dec_f,
                        source_delay_seconds=60.0,
                        category=MarketCategory.SPORTS_ML,
                        league=league,
                        home_entity_id=home_id,
                        away_entity_id=away_id,
                        display_name=f"{away_id} @ {home_id} ({team_id} ML)",
                        start_time_utc=start_dt,
                        settlement_time_utc=start_dt + timedelta(hours=4),
                    )
                )

        return quotes


def compute_sharp_consensus_map(
    quotes: Sequence[VenueQuote],
    *,
    devig_method: Literal["power", "multiplicative"] = "power",
) -> dict[tuple[str, str], tuple[float, tuple[Venue, ...]]]:
    """Compute devigged Pinnacle/Circa fair probabilities keyed by `(event_key, outcome_id)`.

    Returns a mapping `(event_key, outcome_entity_id) -> (fair_prob, sharp_sources)`.
    """
    # Group two-sided sharp quotes by (event_key, venue)
    by_event_venue: dict[tuple[str, Venue], dict[str, float]] = defaultdict(dict)
    for q in quotes:
        if q.venue not in SHARP_BOOK_VENUES or q.is_three_way:
            continue
        if q.decimal_odds is None or q.decimal_odds <= 1.0:
            continue
        by_event_venue[(q.event_key, q.venue)][q.outcome_entity_id] = decimal_to_implied_prob(
            q.decimal_odds
        )

    per_outcome: dict[tuple[str, str], list[tuple[Venue, float, float]]] = defaultdict(list)
    devig_fn = power_devig if devig_method == "power" else multiplicative_devig

    for (event_key, venue), outcome_probs in by_event_venue.items():
        if len(outcome_probs) != 2:
            continue
        outcomes = list(outcome_probs.keys())
        raw_probs = [outcome_probs[o] for o in outcomes]
        overround = sum(raw_probs)
        try:
            fair_probs = devig_fn(raw_probs)
        except ValueError:
            continue
        for outcome_id, fair_p in zip(outcomes, fair_probs, strict=True):
            per_outcome[(event_key, outcome_id)].append((venue, fair_p, overround))

    result: dict[tuple[str, str], tuple[float, tuple[Venue, ...]]] = {}
    for key, entries in per_outcome.items():
        sources = tuple(sorted({v for v, _, _ in entries}, key=lambda v: v.value))
        blended = blend_sharp_consensus([(fp, ov) for _, fp, ov in entries])
        result[key] = (blended, sources)
    return result

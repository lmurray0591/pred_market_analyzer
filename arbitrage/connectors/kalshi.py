"""Kalshi REST v2 connector for cross-platform Sports & Entertainment arbitrage/+EV.

Features:
- Dual-host read/write routing (`external-api-read.kalshi.com` for GET, `external-api.kalshi.com`
  for POST/DELETE) with automatic fallback to `api.elections.kalshi.com/trade-api/v2`.
- Reuses `KalshiCredentials` and `KalshiAdapter` RSA-PSS signing & orderbook parsing from
  `src/execution/adapter.py` without modifying `src/`.
- Polite token-bucket rate limiting (`<= 3.5 req/s` unauthenticated, `<= 15 req/s` authenticated).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx

from arbitrage.config import ArbConfig
from arbitrage.connectors.base import AsyncTokenBucket, VenueConnector, request_with_retry
from arbitrage.fees import is_kalshi_maker_fee_series
from arbitrage.matcher import (
    build_entertainment_event_key,
    build_futures_event_key,
    build_sports_event_key,
    canonicalize_entertainment_category,
    canonicalize_entertainment_nominee,
    canonicalize_team,
)
from arbitrage.schemas import (
    AuthStatus,
    BookLevel,
    League,
    MarketCategory,
    Venue,
    VenueQuote,
)
from src.execution.adapter import KalshiAdapter, KalshiCredentials

logger = logging.getLogger(__name__)

# Active Kalshi series tickers by league
KALSHI_SPORTS_ML_SERIES: dict[League, str] = {
    League.NFL: "KXNFLGAME",
    League.NBA: "KXNBAGAME",
    League.NHL: "KXNHLGAME",
    League.MLB: "KXMLBGAME",
}

KALSHI_SPORTS_FUTURES_SERIES: dict[League, str] = {
    League.NFL: "KXSB",
    League.NBA: "KXNBA",
    League.NHL: "KXNHL",
    League.MLB: "KXMLB",
}

KALSHI_ENTERTAINMENT_SERIES: dict[League, tuple[str, ...]] = {
    League.OSCARS: ("KXOSCARPIC", "KXOSCARACT", "KXOSCARACTRESS"),
    League.GRAMMYS: ("KXGRAMMYAOTY", "KXGRAMMYBNA"),
}

_MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

_EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})([A-Z]+)$")
_VS_RULES_RE = re.compile(
    r"the\s+([A-Za-z0-9.\s]+?)\s+(?:vs\.?|at|@)\s+([A-Za-z0-9.\s]+?)\s+"
    r"(?:Pro\s+Football|Pro\s+Basketball|Pro\s+Hockey|Pro\s+Baseball|NFL|NBA|NHL|MLB|game)",
    re.IGNORECASE,
)
_AT_TITLE_RE = re.compile(
    r"^([A-Za-z0-9.\s]+?)\s+(?:at|@|vs\.?)\s+([A-Za-z0-9.\s]+?)(?:\s+Winner|\?|$)", re.IGNORECASE
)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _safe_price(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if 0.0001 <= val <= 0.9999:
        return round(val, 4)
    return None


def _safe_float(raw: Any, default: float = 0.0) -> float:
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _split_team_pair_code(league: League, compact_teams: str) -> tuple[str | None, str | None]:
    """Split a concatenated Kalshi matchup suffix like `SFKC` or `DENNE` into `(away, home)`."""
    s = compact_teams.upper()
    for split_idx in range(2, len(s) - 1):
        left = canonicalize_team(league, s[:split_idx])
        right = canonicalize_team(league, s[split_idx:])
        if left and right and left != right:
            return left, right
    return None, None


class KalshiArbConnector(VenueConnector):
    """Kalshi REST v2 connector supporting dual read/write hosts, fallback, and Sports/Ent."""

    venue_name = Venue.KALSHI.value

    def __init__(
        self,
        config: ArbConfig | None = None,
        credentials: KalshiCredentials | None = None,
        *,
        read_client: httpx.AsyncClient | None = None,
        write_client: httpx.AsyncClient | None = None,
        http_timeout: float = 12.0,
    ) -> None:
        self.config = config or ArbConfig.from_env()
        self.credentials = credentials if credentials is not None else KalshiCredentials.from_env()
        self._external_read_client = read_client
        self._external_write_client = write_client
        self._managed_read_client: httpx.AsyncClient | None = None
        self._managed_write_client: httpx.AsyncClient | None = None
        self._active_read_url = self.config.kalshi_read_base_url.rstrip("/")
        self._active_write_url = self.config.kalshi_write_base_url.rstrip("/")
        self.http_timeout = float(http_timeout)

        # Reuse existing src/ KalshiAdapter solely for RSA-PSS signing & orderbook parsing
        self._signer = KalshiAdapter(
            credentials=KalshiCredentials(
                api_key_id=self.credentials.api_key_id,
                private_key_pem=self.credentials.private_key_pem,
                base_url=self._active_write_url,
            ),
            dry_run=True,
        )
        rate = 15.0 if self.has_credentials else 3.5
        self._rate_limiter = AsyncTokenBucket(rate_per_sec=rate, burst=min(4.0, rate))
        self._series_fee_cache: dict[str, tuple[float, bool]] = {}

    @property
    def has_credentials(self) -> bool:
        return self.credentials.is_configured

    def build_auth_headers(
        self,
        method: str,
        path: str,
        timestamp_ms: int | None = None,
    ) -> dict[str, str]:
        return self._signer.build_auth_headers(method, path, timestamp_ms=timestamp_ms)

    def _get_read_client(self) -> httpx.AsyncClient:
        if self._external_read_client is not None:
            return self._external_read_client
        if self._managed_read_client is None or self._managed_read_client.is_closed:
            self._managed_read_client = httpx.AsyncClient(
                base_url=self._active_read_url,
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1"},
            )
        return self._managed_read_client

    def _get_write_client(self) -> httpx.AsyncClient:
        if self._external_write_client is not None:
            return self._external_write_client
        if self._managed_write_client is None or self._managed_write_client.is_closed:
            self._managed_write_client = httpx.AsyncClient(
                base_url=self._active_write_url,
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1"},
            )
        return self._managed_write_client

    async def connect(self) -> None:
        self._get_read_client()
        self._get_write_client()

    async def disconnect(self) -> None:
        if self._managed_read_client is not None and not self._managed_read_client.is_closed:
            await self._managed_read_client.aclose()
            self._managed_read_client = None
        if self._managed_write_client is not None and not self._managed_write_client.is_closed:
            await self._managed_write_client.aclose()
            self._managed_write_client = None

    async def _get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        authenticated: bool = False,
    ) -> httpx.Response:
        headers = self.build_auth_headers("GET", path) if authenticated else {}
        client = self._get_read_client()
        try:
            return await request_with_retry(
                client,
                "GET",
                path,
                rate_limiter=self._rate_limiter,
                params=params,
                headers=headers,
            )
        except httpx.ConnectError:
            fallback = self.config.kalshi_fallback_base_url.rstrip("/")
            if self._external_read_client is None and self._active_read_url != fallback:
                logger.warning(
                    "Kalshi read host %s unreachable; falling back to %s",
                    self._active_read_url,
                    fallback,
                )
                self._active_read_url = fallback
                if self._managed_read_client is not None:
                    await self._managed_read_client.aclose()
                    self._managed_read_client = None
                return await request_with_retry(
                    self._get_read_client(),
                    "GET",
                    path,
                    rate_limiter=self._rate_limiter,
                    params=params,
                    headers=headers,
                )
            raise

    async def _post(
        self,
        path: str,
        *,
        json_body: dict[str, Any],
    ) -> httpx.Response:
        headers = self.build_auth_headers("POST", path)
        client = self._get_write_client()
        return await request_with_retry(
            client,
            "POST",
            path,
            rate_limiter=self._rate_limiter,
            json=json_body,
            headers=headers,
        )

    async def verify_auth(self) -> AuthStatus:
        """Non-destructive check: signed GET /portfolio/balance if keys exist, else status."""
        if not self.has_credentials:
            try:
                resp = await self._get("/exchange/status", authenticated=False)
                ok = resp.status_code == 200
                return AuthStatus(
                    venue=self.venue_name,
                    configured=False,
                    authenticated=False,
                    ok=ok,
                    message=(
                        "Public read API reachable (credentials not configured)"
                        if ok
                        else f"Public status returned HTTP {resp.status_code}"
                    ),
                )
            except Exception as exc:
                return AuthStatus(
                    venue=self.venue_name,
                    configured=False,
                    authenticated=False,
                    ok=False,
                    message=f"Public status check failed: {exc}",
                )

        try:
            resp = await self._get("/portfolio/balance", authenticated=True)
            resp.raise_for_status()
            data = resp.json()
            if "balance_dollars" in data and data["balance_dollars"] is not None:
                balance = float(data["balance_dollars"])
            else:
                balance = float(data.get("balance", 0)) / 100.0
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=True,
                ok=True,
                balance_usd=round(balance, 4),
                message=f"Authenticated; balance=${balance:.2f}",
            )
        except Exception as exc:
            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=False,
                ok=False,
                message=f"Authenticated balance check failed: {exc}",
            )

    async def fetch_orderbook(
        self, ticker: str
    ) -> tuple[tuple[BookLevel, ...], tuple[BookLevel, ...]]:
        """Fetch live L2 orderbook using Kalshi's `orderbook_fp` (with legacy cent fallback)."""
        safe_ticker = quote(ticker, safe="")
        resp = await self._get(f"/markets/{safe_ticker}/orderbook", authenticated=False)
        resp.raise_for_status()
        snap = KalshiAdapter.parse_kalshi_orderbook_message(
            resp.json(),
            event_id=ticker,
            threshold=0.0,
            market_id=ticker,
        )
        bids = tuple(
            BookLevel(price=lvl.price, size=float(lvl.size))
            for lvl in sorted(snap.bids, key=lambda x: x.price, reverse=True)
            if 0.0001 <= lvl.price <= 0.9999 and lvl.size > 0
        )
        asks = tuple(
            BookLevel(price=lvl.price, size=float(lvl.size))
            for lvl in sorted(snap.asks, key=lambda x: x.price)
            if 0.0001 <= lvl.price <= 0.9999 and lvl.size > 0
        )
        return bids, asks

    async def fetch_series_fee_info(self, series_ticker: str) -> tuple[float, bool]:
        """Return `(fee_multiplier, is_maker_fee_series)` for `series_ticker`."""
        key = series_ticker.upper()
        if key in self._series_fee_cache:
            return self._series_fee_cache[key]
        default_maker = is_kalshi_maker_fee_series(key)
        try:
            resp = await self._get(f"/series/{quote(key, safe='')}", authenticated=False)
            if resp.status_code == 200:
                series = resp.json().get("series", resp.json())
                mult = _safe_float(series.get("fee_multiplier"), 1.0)
                fee_type = str(series.get("fee_type", "")).lower()
                maker_flag = default_maker or ("maker" in fee_type)
                self._series_fee_cache[key] = (mult, maker_flag)
                return mult, maker_flag
        except Exception:
            pass
        self._series_fee_cache[key] = (1.0, default_maker)
        return 1.0, default_maker

    def _parse_sports_ml_market(
        self,
        m: dict[str, Any],
        league: League,
        series_ticker: str,
        fee_multiplier: float,
        is_maker_fee_series_flag: bool,
        bids: tuple[BookLevel, ...] = (),
        asks: tuple[BookLevel, ...] = (),
    ) -> VenueQuote | None:
        ticker = str(m.get("ticker", ""))
        event_ticker = str(m.get("event_ticker", ""))
        if not ticker:
            return None

        # Determine outcome team from ticker suffix or yes_sub_title
        suffix = ticker.rsplit("-", 1)[-1] if "-" in ticker else ""
        outcome_team = canonicalize_team(league, suffix) or canonicalize_team(
            league, str(m.get("yes_sub_title") or "")
        )
        if not outcome_team:
            return None

        # Determine away/home matchup and scheduled date
        away_id: str | None = None
        home_id: str | None = None
        event_date: datetime | None = None

        match_ev = _EVENT_DATE_RE.search(event_ticker.upper())
        if match_ev:
            yy, mon_str, dd, teams_blob = match_ev.groups()
            month = _MONTH_MAP.get(mon_str)
            if month:
                event_date = datetime(2000 + int(yy), month, int(dd), 12, 0, tzinfo=UTC)
            away_id, home_id = _split_team_pair_code(league, teams_blob)

        if not (away_id and home_id):
            rules_text = str(m.get("rules_primary") or "")
            m_vs = _VS_RULES_RE.search(rules_text)
            if m_vs:
                t1 = canonicalize_team(league, m_vs.group(1))
                t2 = canonicalize_team(league, m_vs.group(2))
                if t1 and t2 and t1 != t2:
                    away_id, home_id = t1, t2

        if not (away_id and home_id):
            title_text = str(m.get("title") or "")
            m_at = _AT_TITLE_RE.search(title_text)
            if m_at:
                t1 = canonicalize_team(league, m_at.group(1))
                t2 = canonicalize_team(league, m_at.group(2))
                if t1 and t2 and t1 != t2:
                    away_id, home_id = t1, t2

        if not (away_id and home_id):
            return None

        start_dt = (
            _parse_iso_utc(m.get("occurrence_datetime"))
            or event_date
            or _parse_iso_utc(m.get("expected_expiration_time"))
            or datetime.now(UTC)
        )
        settle_dt = (
            _parse_iso_utc(m.get("expected_expiration_time"))
            or _parse_iso_utc(m.get("close_time"))
            or (start_dt + timedelta(hours=4))
        )

        yes_bid = bids[0].price if bids else _safe_price(m.get("yes_bid_dollars"))
        yes_ask = asks[0].price if asks else _safe_price(m.get("yes_ask_dollars"))
        yes_bid_size = bids[0].size if bids else _safe_float(m.get("yes_bid_size_fp"), 0.0)
        yes_ask_size = asks[0].size if asks else _safe_float(m.get("yes_ask_size_fp"), 0.0)

        if yes_bid is not None and yes_ask is not None and yes_bid >= yes_ask:
            return None

        event_key = build_sports_event_key(league, away_id, home_id, start_dt)
        min_tick = 0.01
        price_ranges = m.get("price_ranges")
        if isinstance(price_ranges, list) and price_ranges:
            step = _safe_float(price_ranges[0].get("step"), 0.01)
            if 0.0001 <= step <= 0.1:
                min_tick = step

        return VenueQuote(
            venue=Venue.KALSHI,
            event_key=event_key,
            outcome_entity_id=outcome_team,
            venue_market_id=ticker,
            venue_side_label="YES",
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            yes_bid_size=yes_bid_size,
            yes_ask_size=yes_ask_size,
            bids=bids,
            asks=asks,
            series_ticker=series_ticker,
            fee_multiplier=fee_multiplier,
            is_maker_fee_series=is_maker_fee_series_flag,
            min_tick_size=min_tick,
            category=MarketCategory.SPORTS_ML,
            league=league,
            home_entity_id=home_id,
            away_entity_id=away_id,
            display_name=f"{away_id} @ {home_id} ({outcome_team} YES)",
            start_time_utc=start_dt,
            settlement_time_utc=settle_dt,
            is_regular_season="playoff" not in str(m.get("rules_primary", "")).lower(),
            raw_metadata={"event_ticker": event_ticker},
        )

    def _parse_sports_futures_market(
        self,
        m: dict[str, Any],
        league: League,
        series_ticker: str,
        fee_multiplier: float,
        is_maker_fee_series_flag: bool,
    ) -> VenueQuote | None:
        ticker = str(m.get("ticker", ""))
        event_ticker = str(m.get("event_ticker", ""))
        if not ticker:
            return None
        suffix = ticker.rsplit("-", 1)[-1] if "-" in ticker else ""
        team_id = canonicalize_team(league, suffix) or canonicalize_team(
            league, str(m.get("yes_sub_title") or "")
        )
        if not team_id:
            return None
        year_match = re.search(r"-(\d{2})(?:-|$)", event_ticker)
        season_year = 2000 + int(year_match.group(1)) if year_match else datetime.now(UTC).year + 1
        settle_dt = (
            _parse_iso_utc(m.get("expected_expiration_time"))
            or _parse_iso_utc(m.get("close_time"))
            or (datetime.now(UTC) + timedelta(days=90))
        )
        yes_bid = _safe_price(m.get("yes_bid_dollars"))
        yes_ask = _safe_price(m.get("yes_ask_dollars"))
        if yes_bid is not None and yes_ask is not None and yes_bid >= yes_ask:
            return None

        return VenueQuote(
            venue=Venue.KALSHI,
            event_key=build_futures_event_key(league, season_year, team_id),
            outcome_entity_id=team_id,
            venue_market_id=ticker,
            venue_side_label="YES",
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            yes_bid_size=_safe_float(m.get("yes_bid_size_fp"), 0.0),
            yes_ask_size=_safe_float(m.get("yes_ask_size_fp"), 0.0),
            series_ticker=series_ticker,
            fee_multiplier=fee_multiplier,
            is_maker_fee_series=is_maker_fee_series_flag,
            category=MarketCategory.SPORTS_FUTURES,
            league=league,
            display_name=f"{league.value.upper()} {season_year} Champion: {team_id}",
            start_time_utc=_parse_iso_utc(m.get("open_time")) or datetime.now(UTC),
            settlement_time_utc=settle_dt,
            raw_metadata={"event_ticker": event_ticker},
        )

    def _parse_entertainment_market(
        self,
        m: dict[str, Any],
        league: League,
        series_ticker: str,
        fee_multiplier: float,
        is_maker_fee_series_flag: bool,
        bids: tuple[BookLevel, ...] = (),
        asks: tuple[BookLevel, ...] = (),
    ) -> VenueQuote | None:
        ticker = str(m.get("ticker", ""))
        event_ticker = str(m.get("event_ticker", ""))
        if not ticker:
            return None

        custom_strike = m.get("custom_strike") or {}
        raw_nominee = (
            (custom_strike.get("Nominee") if isinstance(custom_strike, dict) else None)
            or m.get("yes_sub_title")
            or (ticker.rsplit("-", 1)[-1] if "-" in ticker else "")
        )
        nominee_id = canonicalize_entertainment_nominee(str(raw_nominee or ""))
        if not nominee_id:
            return None

        year_match = re.search(r"-(\d{2})(?:-|$)", event_ticker)
        ceremony_year = (
            2000 + int(year_match.group(1)) if year_match else datetime.now(UTC).year + 1
        )
        cat_slug = canonicalize_entertainment_category(series_ticker)
        title_rules = f"{m.get('title', '')} {m.get('rules_primary', '')}".lower()
        if ("nominat" in title_rules or "nom" in series_ticker.lower()) and not cat_slug.endswith(
            "_nom"
        ):
            cat_slug = f"{cat_slug}_nom"

        settle_dt = (
            _parse_iso_utc(m.get("expected_expiration_time"))
            or _parse_iso_utc(m.get("close_time"))
            or (datetime.now(UTC) + timedelta(days=90))
        )
        yes_bid = bids[0].price if bids else _safe_price(m.get("yes_bid_dollars"))
        yes_ask = asks[0].price if asks else _safe_price(m.get("yes_ask_dollars"))
        yes_bid_size = bids[0].size if bids else _safe_float(m.get("yes_bid_size_fp"), 0.0)
        yes_ask_size = asks[0].size if asks else _safe_float(m.get("yes_ask_size_fp"), 0.0)
        if yes_bid is not None and yes_ask is not None and yes_bid >= yes_ask:
            return None

        return VenueQuote(
            venue=Venue.KALSHI,
            event_key=build_entertainment_event_key(league, ceremony_year, cat_slug, nominee_id),
            outcome_entity_id=nominee_id,
            venue_market_id=ticker,
            venue_side_label="YES",
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            yes_bid_size=yes_bid_size,
            yes_ask_size=yes_ask_size,
            bids=bids,
            asks=asks,
            series_ticker=series_ticker,
            fee_multiplier=fee_multiplier,
            is_maker_fee_series=is_maker_fee_series_flag,
            category=MarketCategory.ENTERTAINMENT,
            league=league,
            display_name=f"{league.value.title()} {ceremony_year} {cat_slug}: {raw_nominee}",
            start_time_utc=_parse_iso_utc(m.get("open_time")) or datetime.now(UTC),
            settlement_time_utc=settle_dt,
            raw_metadata={"event_ticker": event_ticker, "raw_nominee": str(raw_nominee)},
        )

    async def fetch_quotes(
        self,
        leagues: Sequence[League],
        *,
        include_orderbook: bool = False,
        include_futures: bool = False,
        max_markets_per_series: int = 200,
    ) -> list[VenueQuote]:
        """Fetch live public quotes from Kalshi, prioritizing soonest-starting events."""
        quotes: list[VenueQuote] = []
        fetch_limit = str(max(200, int(max_markets_per_series)))

        for league in leagues:
            if league in KALSHI_SPORTS_ML_SERIES:
                series = KALSHI_SPORTS_ML_SERIES[league]
                fee_mult, maker_flag = 1.0, is_kalshi_maker_fee_series(series)
                resp = await self._get(
                    "/markets",
                    params={
                        "series_ticker": series,
                        "status": "open",
                        "limit": fetch_limit,
                    },
                )
                resp.raise_for_status()
                series_quotes: list[VenueQuote] = []
                for m in resp.json().get("markets", []) or []:
                    bids: tuple[BookLevel, ...] = ()
                    asks: tuple[BookLevel, ...] = ()
                    if include_orderbook and m.get("ticker"):
                        try:
                            bids, asks = await self.fetch_orderbook(str(m["ticker"]))
                        except Exception as exc:
                            logger.debug(
                                "Kalshi orderbook fetch failed for %s: %s", m["ticker"], exc
                            )
                    q = self._parse_sports_ml_market(
                        m, league, series, fee_mult, maker_flag, bids=bids, asks=asks
                    )
                    if q is not None:
                        series_quotes.append(q)
                series_quotes.sort(
                    key=lambda x: x.start_time_utc or datetime.max.replace(tzinfo=UTC)
                )
                quotes.extend(series_quotes[:max_markets_per_series])

                if include_futures and league in KALSHI_SPORTS_FUTURES_SERIES:
                    f_series = KALSHI_SPORTS_FUTURES_SERIES[league]
                    f_resp = await self._get(
                        "/markets",
                        params={"series_ticker": f_series, "status": "open", "limit": "50"},
                    )
                    if f_resp.status_code == 200:
                        for m in f_resp.json().get("markets", []) or []:
                            fq = self._parse_sports_futures_market(
                                m, league, f_series, 1.0, is_kalshi_maker_fee_series(f_series)
                            )
                            if fq is not None:
                                quotes.append(fq)

            elif league in KALSHI_ENTERTAINMENT_SERIES:
                for series in KALSHI_ENTERTAINMENT_SERIES[league]:
                    resp = await self._get(
                        "/markets",
                        params={
                            "series_ticker": series,
                            "status": "open",
                            "limit": fetch_limit,
                        },
                    )
                    if resp.status_code != 200:
                        continue
                    ent_quotes: list[VenueQuote] = []
                    for m in resp.json().get("markets", []) or []:
                        bids = ()
                        asks = ()
                        if include_orderbook and m.get("ticker"):
                            try:
                                bids, asks = await self.fetch_orderbook(str(m["ticker"]))
                            except Exception as exc:
                                logger.debug(
                                    "Kalshi orderbook fetch failed for %s: %s", m["ticker"], exc
                                )
                        q = self._parse_entertainment_market(
                            m, league, series, 1.0, False, bids=bids, asks=asks
                        )
                        if q is not None:
                            ent_quotes.append(q)
                    quotes.extend(ent_quotes[:max_markets_per_series])

        return quotes

    async def submit_limit_order(
        self,
        *,
        ticker: str,
        side: str,
        contracts: int,
        limit_price: float,
        client_order_id: str,
        time_in_force: str = "good_till_canceled",
    ) -> dict[str, Any]:
        """Submit a live signed order to Kalshi write host. Caller MUST enforce live guardrails."""
        if not self.has_credentials:
            raise PermissionError("Kalshi credentials are not configured")
        yes_price = max(0.01, min(0.99, round(limit_price, 4)))
        payload = {
            "ticker": ticker,
            "client_order_id": client_order_id,
            "side": "bid" if side == "BUY_YES" else "ask",
            "count": f"{contracts:.2f}",
            "price": f"{yes_price:.4f}",
            "time_in_force": time_in_force,
            "self_trade_prevention_type": "taker_at_cross",
        }
        resp = await self._post("/portfolio/events/orders", json_body=payload)
        resp.raise_for_status()
        return dict(resp.json())

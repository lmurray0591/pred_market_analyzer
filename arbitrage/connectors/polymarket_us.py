"""Polymarket US (QCX LLC CFTC DCM) REST connector.

Endpoints:
- Public reads (zero auth): `https://gateway.polymarket.us`
  - `GET /v1/markets?categories=sports&closed=false&limit=100`
  - `GET /v1/markets?categories=culture&closed=false&limit=100` (category is `culture`)
  - `GET /v1/search?query=...` (targeted discovery for NFL/NBA/NHL/MLB/Oscars/Grammys)
  - `GET /v1/markets/{slug}/bbo` and `GET /v1/markets/{slug}/book`
- Authenticated trading & preview (Ed25519): `https://api.polymarket.us`
  - `GET /v1/account/balances`
  - `POST /v1/orders/preview` (non-executing fee/slippage preview)
  - `POST /v1/orders` (live order submission, strictly guarded)
"""

from __future__ import annotations

import base64
import logging
import os
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from arbitrage.config import ArbConfig
from arbitrage.connectors.base import AsyncTokenBucket, VenueConnector, request_with_retry
from arbitrage.matcher import (
    build_entertainment_event_key,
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

logger = logging.getLogger(__name__)


class PolymarketStopgapError(RuntimeError):
    """Raised when Polymarket US rejects an order due to its 5-second latency stopgap."""


class PolymarketUSCredentials(BaseModel):
    """Polymarket US Ed25519 API credentials loaded from environment variables."""

    model_config = ConfigDict(frozen=True)

    api_key: str = ""
    private_key_raw: SecretStr = Field(default=SecretStr(""))

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip() and self.private_key_raw.get_secret_value().strip())

    @classmethod
    def from_env(cls) -> PolymarketUSCredentials:
        api_key = os.environ.get("POLYMARKET_US_API_KEY", "").strip()
        raw_key = os.environ.get("POLYMARKET_US_PRIVATE_KEY", "").strip()
        key_path = os.environ.get("POLYMARKET_US_PRIVATE_KEY_PATH", "").strip()
        if not raw_key and key_path:
            p = Path(key_path).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"POLYMARKET_US_PRIVATE_KEY_PATH not found: {p}")
            raw_key = p.read_text(encoding="utf-8").strip()
        elif "\\n" in raw_key:
            raw_key = raw_key.replace("\\n", "\n")
        return cls(api_key=api_key, private_key_raw=SecretStr(raw_key))


def load_ed25519_private_key(raw_key: str) -> ed25519.Ed25519PrivateKey:
    """Parse an Ed25519 private key from PEM, base64 (32/64 bytes), or hex (32/64 bytes)."""
    cleaned = raw_key.strip()
    if "BEGIN PRIVATE KEY" in cleaned or "BEGIN OPENSSH" in cleaned:
        loaded = serialization.load_pem_private_key(cleaned.encode("utf-8"), password=None)
        if not isinstance(loaded, ed25519.Ed25519PrivateKey):
            raise TypeError("Polymarket US PEM key is not an Ed25519 private key")
        return loaded

    # Try hex first if strictly hex characters and 64/128 chars
    if re.fullmatch(r"[0-9a-fA-F]{64}|[0-9a-fA-F]{128}", cleaned):
        key_bytes = bytes.fromhex(cleaned)
    else:
        key_bytes = base64.b64decode(cleaned)

    if len(key_bytes) == 64:
        # Standard NaCl/libsodium 64-byte secret key = 32-byte seed || 32-byte pubkey
        key_bytes = key_bytes[:32]
    if len(key_bytes) != 32:
        raise ValueError(
            f"Expected 32-byte Ed25519 seed (or 64-byte key), got {len(key_bytes)} bytes"
        )
    return ed25519.Ed25519PrivateKey.from_private_bytes(key_bytes)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _extract_px(obj: Any) -> float | None:
    if obj is None:
        return None
    raw = obj.get("value") if isinstance(obj, dict) else obj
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


_LEAGUE_SEARCH_QUERIES: dict[League, str] = {
    League.NFL: "nfl",
    League.NBA: "nba",
    League.NHL: "nhl",
    League.MLB: "mlb",
    League.OSCARS: "oscar",
    League.GRAMMYS: "grammy",
}

_SPORTS_SLUG_LEAGUE_RE = re.compile(r"^[a-z]+-(nfl|nba|nhl|mlb)-", re.IGNORECASE)
_DESC_NOMINEE_RE = re.compile(
    r"settle\s+to\s+Yes\s+if\s+(.+?)\s+(?:wins|has\s+won)\s+(.+?)\s+at\s+the",
    re.IGNORECASE,
)


def _infer_sports_league(market: dict[str, Any]) -> League | None:
    slug = str(market.get("slug", "")).lower()
    m = _SPORTS_SLUG_LEAGUE_RE.match(slug)
    if m:
        return League(m.group(1).lower())
    smt = str(market.get("sportsMarketType", "")).lower()
    if "football" in smt:
        return League.NFL
    if "basketball" in smt:
        return League.NBA
    if "hockey" in smt:
        return League.NHL
    if "baseball" in smt:
        return League.MLB
    return None


def _infer_entertainment_league(market: dict[str, Any]) -> League | None:
    slug = str(market.get("slug", "")).lower()
    question = str(market.get("question", "")).lower()
    if "oscar" in slug or "oscar" in question or "academy award" in question:
        return League.OSCARS
    if "grammy" in slug or "grammy" in question:
        return League.GRAMMYS
    if "box-office" in slug or "box office" in question:
        return League.BOX_OFFICE
    return None


class PolymarketUSConnector(VenueConnector):
    """Polymarket US REST connector (gateway public reads + api.polymarket.us Ed25519)."""

    venue_name = Venue.POLYMARKET_US.value

    def __init__(
        self,
        config: ArbConfig | None = None,
        credentials: PolymarketUSCredentials | None = None,
        *,
        gateway_client: httpx.AsyncClient | None = None,
        api_client: httpx.AsyncClient | None = None,
        http_timeout: float = 12.0,
    ) -> None:
        self.config = config or ArbConfig.from_env()
        self.credentials = (
            credentials if credentials is not None else PolymarketUSCredentials.from_env()
        )
        self._external_gateway_client = gateway_client
        self._external_api_client = api_client
        self._managed_gateway_client: httpx.AsyncClient | None = None
        self._managed_api_client: httpx.AsyncClient | None = None
        self.http_timeout = float(http_timeout)
        self._ed25519_key: ed25519.Ed25519PrivateKey | None = None
        # Cap below 25 req/s shared IP/CF POP limit
        self._rate_limiter = AsyncTokenBucket(rate_per_sec=12.0, burst=6.0)

    @property
    def has_credentials(self) -> bool:
        return self.credentials.is_configured

    def _load_private_key(self) -> ed25519.Ed25519PrivateKey:
        if self._ed25519_key is not None:
            return self._ed25519_key
        if not self.has_credentials:
            raise PermissionError("Polymarket US API credentials are not configured")
        self._ed25519_key = load_ed25519_private_key(
            self.credentials.private_key_raw.get_secret_value()
        )
        return self._ed25519_key

    def build_auth_headers(
        self,
        method: str,
        path: str,
        timestamp_ms: int | None = None,
    ) -> dict[str, str]:
        """Build Ed25519 authentication headers for `api.polymarket.us`."""
        key = self._load_private_key()
        ts_str = str(int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms))
        clean_path = path.split("?", 1)[0]
        if not clean_path.startswith("/"):
            clean_path = f"/{clean_path}"
        message = f"{ts_str}{method.upper()}{clean_path}".encode()
        sig = key.sign(message)
        return {
            "X-PM-Access-Key": self.credentials.api_key.strip(),
            "X-PM-Timestamp": ts_str,
            "X-PM-Signature": base64.b64encode(sig).decode("ascii"),
        }

    def _get_gateway_client(self) -> httpx.AsyncClient:
        if self._external_gateway_client is not None:
            return self._external_gateway_client
        if self._managed_gateway_client is None or self._managed_gateway_client.is_closed:
            self._managed_gateway_client = httpx.AsyncClient(
                base_url=self.config.polymarket_us_gateway_url.rstrip("/"),
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1"},
            )
        return self._managed_gateway_client

    def _get_api_client(self) -> httpx.AsyncClient:
        if self._external_api_client is not None:
            return self._external_api_client
        if self._managed_api_client is None or self._managed_api_client.is_closed:
            self._managed_api_client = httpx.AsyncClient(
                base_url=self.config.polymarket_us_api_url.rstrip("/"),
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-arb/0.1"},
            )
        return self._managed_api_client

    async def connect(self) -> None:
        self._get_gateway_client()
        self._get_api_client()

    async def disconnect(self) -> None:
        if self._managed_gateway_client is not None and not self._managed_gateway_client.is_closed:
            await self._managed_gateway_client.aclose()
            self._managed_gateway_client = None
        if self._managed_api_client is not None and not self._managed_api_client.is_closed:
            await self._managed_api_client.aclose()
            self._managed_api_client = None

    @staticmethod
    def _check_stopgap(resp: httpx.Response) -> None:
        if resp.status_code in {400, 503} and "Order Processing Max Delay Exceeded" in resp.text:
            raise PolymarketStopgapError(
                f"Polymarket US 5s latency stopgap triggered (HTTP {resp.status_code}): "
                f"{resp.text[:200]}"
            )

    async def verify_auth(self, *, run_preview: bool = False) -> AuthStatus:
        """Non-destructive check: public gateway + Ed25519 `GET /v1/account/balances`."""
        if not self.has_credentials:
            try:
                resp = await request_with_retry(
                    self._get_gateway_client(),
                    "GET",
                    "/v1/markets",
                    rate_limiter=self._rate_limiter,
                    params={"categories": "sports", "closed": "false", "limit": "1"},
                )
                ok = resp.status_code == 200
                return AuthStatus(
                    venue=self.venue_name,
                    configured=False,
                    authenticated=False,
                    ok=ok,
                    message=(
                        "Public gateway.polymarket.us reachable (Ed25519 keys not configured)"
                        if ok
                        else f"Public gateway returned HTTP {resp.status_code}"
                    ),
                )
            except Exception as exc:
                return AuthStatus(
                    venue=self.venue_name,
                    configured=False,
                    authenticated=False,
                    ok=False,
                    message=f"Public gateway check failed: {exc}",
                )

        try:
            path = "/v1/account/balances"
            headers = self.build_auth_headers("GET", path)
            resp = await request_with_retry(
                self._get_api_client(),
                "GET",
                path,
                rate_limiter=self._rate_limiter,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
            balance = 0.0
            balances = data.get("balances")
            if isinstance(balances, list) and balances:
                balance = _safe_float(balances[0].get("currentBalance"), 0.0)
            elif "balance" in data:
                balance = _safe_float(data.get("balance"), 0.0)

            preview_ok: bool | None = None
            if run_preview:
                # Non-executing preview check on an active market if available
                m_resp = await request_with_retry(
                    self._get_gateway_client(),
                    "GET",
                    "/v1/markets",
                    rate_limiter=self._rate_limiter,
                    params={"categories": "sports", "closed": "false", "limit": "1"},
                )
                markets = m_resp.json().get("markets", []) if m_resp.status_code == 200 else []
                if markets and markets[0].get("slug"):
                    await self.preview_order(
                        market_slug=str(markets[0]["slug"]),
                        side="BUY_YES",
                        contracts=1,
                        limit_price=0.50,
                    )
                    preview_ok = True

            return AuthStatus(
                venue=self.venue_name,
                configured=True,
                authenticated=True,
                ok=True,
                balance_usd=round(balance, 4),
                preview_ok=preview_ok,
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

    async def fetch_bbo(self, slug: str) -> dict[str, Any]:
        """Fetch top-of-book BBO from `GET /v1/markets/{slug}/bbo`."""
        resp = await request_with_retry(
            self._get_gateway_client(),
            "GET",
            f"/v1/markets/{quote(slug, safe='')}/bbo",
            rate_limiter=self._rate_limiter,
        )
        resp.raise_for_status()
        data = resp.json()
        return dict(data.get("marketData", data))

    async def fetch_book(self, slug: str) -> tuple[tuple[BookLevel, ...], tuple[BookLevel, ...]]:
        """Fetch full L2 depth from `GET /v1/markets/{slug}/book` (`bids` and `offers`)."""
        resp = await request_with_retry(
            self._get_gateway_client(),
            "GET",
            f"/v1/markets/{quote(slug, safe='')}/book",
            rate_limiter=self._rate_limiter,
        )
        resp.raise_for_status()
        data = resp.json()
        md = data.get("marketData", data)
        bids: list[BookLevel] = []
        asks: list[BookLevel] = []
        for raw_lvl in md.get("bids", []) or []:
            px = _extract_px(raw_lvl.get("px", raw_lvl.get("price")))
            qty = _safe_float(raw_lvl.get("qty", raw_lvl.get("size")), 0.0)
            if px is not None and qty > 0.0:
                bids.append(BookLevel(price=px, size=qty))
        raw_asks = md.get("offers") if "offers" in md else md.get("asks", [])
        for raw_lvl in raw_asks or []:
            px = _extract_px(raw_lvl.get("px", raw_lvl.get("price")))
            qty = _safe_float(raw_lvl.get("qty", raw_lvl.get("size")), 0.0)
            if px is not None and qty > 0.0:
                asks.append(BookLevel(price=px, size=qty))
        bids.sort(key=lambda x: x.price, reverse=True)
        asks.sort(key=lambda x: x.price)
        return tuple(bids), tuple(asks)

    def _parse_moneyline_quotes(
        self,
        market: dict[str, Any],
        league: League,
        bids: tuple[BookLevel, ...],
        asks: tuple[BookLevel, ...],
        bbo: dict[str, Any] | None = None,
    ) -> list[VenueQuote]:
        """Parse a single Polymarket US game market into 2 complementary LONG/SHORT VenueQuotes."""
        slug = str(market.get("slug", ""))
        sides = market.get("marketSides") or []
        if not slug or len(sides) < 2:
            return []

        long_side = next((s for s in sides if s.get("long") is True), None)
        short_side = next((s for s in sides if s.get("long") is False), None)
        if long_side is None or short_side is None:
            return []

        def _extract_team(side_obj: dict[str, Any]) -> str | None:
            team = side_obj.get("team") or {}
            for candidate in (
                team.get("abbreviation"),
                team.get("name"),
                side_obj.get("description"),
            ):
                if candidate:
                    canon = canonicalize_team(league, str(candidate))
                    if canon:
                        return canon
            return None

        long_team = _extract_team(long_side)
        short_team = _extract_team(short_side)
        orientation_ambiguous = False
        if not long_team or not short_team or long_team == short_team:
            orientation_ambiguous = True
            long_team = long_team or "UNKNOWN_LONG"
            short_team = short_team or "UNKNOWN_SHORT"

        # Polymarket US convention: long = away team, short = home team
        away_id = long_team
        home_id = short_team

        start_dt = (
            _parse_iso_utc(market.get("gameStartTime"))
            or _parse_iso_utc(market.get("startDate"))
            or datetime.now(UTC)
        )
        # PM US `endDate` includes a ~14-day dispute buffer; use gameStartTime + 4h for SPORTS_ML
        game_start_dt = _parse_iso_utc(market.get("gameStartTime"))
        settle_dt = (
            (game_start_dt + timedelta(hours=4))
            if game_start_dt is not None
            else (_parse_iso_utc(market.get("endDate")) or (start_dt + timedelta(hours=4)))
        )
        event_key = build_sports_event_key(league, away_id, home_id, start_dt)

        best_bid = bids[0].price if bids else (_extract_px(bbo.get("bestBid")) if bbo else None)
        best_ask = asks[0].price if asks else (_extract_px(bbo.get("bestAsk")) if bbo else None)
        best_bid_size = (
            bids[0].size
            if bids
            else (_safe_float(bbo.get("bestBidSize", bbo.get("bidDepth")), 0.0) if bbo else 0.0)
        )
        best_ask_size = (
            asks[0].size
            if asks
            else (_safe_float(bbo.get("bestAskSize", bbo.get("askDepth")), 0.0) if bbo else 0.0)
        )
        if best_bid is not None and best_ask is not None and best_bid >= best_ask:
            return []

        min_tick = _safe_float(market.get("orderPriceMinTickSize"), 0.01)
        if not (0.0001 <= min_tick <= 0.1):
            min_tick = 0.01

        is_reg = "playoff" not in str(market.get("description", "")).lower()
        meta = {
            "orientation_ambiguous": orientation_ambiguous,
            "slug": slug,
            "exchange_end_date": str(market.get("endDate") or ""),
        }

        # 1. Long team (away) quote
        long_quote = VenueQuote(
            venue=Venue.POLYMARKET_US,
            event_key=event_key,
            outcome_entity_id=long_team,
            venue_market_id=slug,
            venue_side_label="LONG",
            yes_bid=best_bid,
            yes_ask=best_ask,
            yes_bid_size=best_bid_size,
            yes_ask_size=best_ask_size,
            bids=bids,
            asks=asks,
            min_tick_size=min_tick,
            category=MarketCategory.SPORTS_ML,
            league=league,
            home_entity_id=home_id,
            away_entity_id=away_id,
            display_name=f"{away_id} @ {home_id} ({long_team} LONG)",
            start_time_utc=start_dt,
            settlement_time_utc=settle_dt,
            is_regular_season=is_reg,
            raw_metadata=meta,
        )

        # 2. Short team (home) complementary quote: bid = 1 - best_ask, ask = 1 - best_bid
        short_bid = round(1.0 - best_ask, 4) if best_ask is not None else None
        short_ask = round(1.0 - best_bid, 4) if best_bid is not None else None
        short_bids = tuple(
            BookLevel(price=round(1.0 - lvl.price, 4), size=lvl.size)
            for lvl in asks
            if 0.0001 <= round(1.0 - lvl.price, 4) <= 0.9999
        )
        short_asks = tuple(
            BookLevel(price=round(1.0 - lvl.price, 4), size=lvl.size)
            for lvl in bids
            if 0.0001 <= round(1.0 - lvl.price, 4) <= 0.9999
        )
        short_quote = VenueQuote(
            venue=Venue.POLYMARKET_US,
            event_key=event_key,
            outcome_entity_id=short_team,
            venue_market_id=slug,
            venue_side_label="SHORT",
            yes_bid=short_bid,
            yes_ask=short_ask,
            yes_bid_size=best_ask_size,
            yes_ask_size=best_bid_size,
            bids=short_bids,
            asks=short_asks,
            min_tick_size=min_tick,
            category=MarketCategory.SPORTS_ML,
            league=league,
            home_entity_id=home_id,
            away_entity_id=away_id,
            display_name=f"{away_id} @ {home_id} ({short_team} SHORT)",
            start_time_utc=start_dt,
            settlement_time_utc=settle_dt,
            is_regular_season=is_reg,
            raw_metadata=meta,
        )
        return [long_quote, short_quote]

    def _parse_culture_quote(
        self,
        market: dict[str, Any],
        league: League,
        bids: tuple[BookLevel, ...],
        asks: tuple[BookLevel, ...],
        bbo: dict[str, Any] | None = None,
    ) -> VenueQuote | None:
        slug = str(market.get("slug", ""))
        if not slug:
            return None

        desc = str(market.get("description") or "")
        question = str(market.get("question") or "")
        m_desc = _DESC_NOMINEE_RE.search(desc)
        if m_desc:
            raw_nominee = m_desc.group(1).strip()
            raw_cat = m_desc.group(2).strip()
        else:
            raw_nominee = slug.rsplit("-", 1)[-1]
            raw_cat = question.split(":")[-1].strip() if ":" in question else slug

        nominee_id = canonicalize_entertainment_nominee(raw_nominee)
        cat_slug = canonicalize_entertainment_category(raw_cat)
        if cat_slug == "unknown" or len(cat_slug) > 30:
            # Try extracting category from slug (e.g., tac-oscars-03-14-2027-bestpic-odysse)
            parts = slug.lower().split("-")
            for part in parts:
                c = canonicalize_entertainment_category(part)
                if c in {"best_picture", "best_actor", "best_actress", "aoty", "bna"}:
                    cat_slug = c
                    break

        # Critical: distinguish Nomination markets from Winner markets (never match across them!)
        is_nomination = (
            "-nom-" in slug.lower() or "nominat" in question.lower() or "nominat" in desc.lower()
        )
        if is_nomination and not cat_slug.endswith("_nom"):
            cat_slug = f"{cat_slug}_nom"

        year_match = re.search(r"(202\d)", slug)
        settle_dt = (
            _parse_iso_utc(market.get("gameStartTime"))
            or _parse_iso_utc(market.get("endDate"))
            or (datetime.now(UTC) + timedelta(days=90))
        )
        ceremony_year = int(year_match.group(1)) if year_match else settle_dt.year

        best_bid = bids[0].price if bids else (_extract_px(bbo.get("bestBid")) if bbo else None)
        best_ask = asks[0].price if asks else (_extract_px(bbo.get("bestAsk")) if bbo else None)
        best_bid_size = (
            bids[0].size
            if bids
            else (_safe_float(bbo.get("bestBidSize", bbo.get("bidDepth")), 0.0) if bbo else 0.0)
        )
        best_ask_size = (
            asks[0].size
            if asks
            else (_safe_float(bbo.get("bestAskSize", bbo.get("askDepth")), 0.0) if bbo else 0.0)
        )
        if best_bid is not None and best_ask is not None and best_bid >= best_ask:
            return None

        return VenueQuote(
            venue=Venue.POLYMARKET_US,
            event_key=build_entertainment_event_key(league, ceremony_year, cat_slug, nominee_id),
            outcome_entity_id=nominee_id,
            venue_market_id=slug,
            venue_side_label="YES",
            yes_bid=best_bid,
            yes_ask=best_ask,
            yes_bid_size=best_bid_size,
            yes_ask_size=best_ask_size,
            bids=bids,
            asks=asks,
            min_tick_size=_safe_float(market.get("orderPriceMinTickSize"), 0.01),
            category=MarketCategory.ENTERTAINMENT,
            league=league,
            display_name=f"{league.value.title()} {ceremony_year} {cat_slug}: {raw_nominee}",
            start_time_utc=_parse_iso_utc(market.get("startDate")) or datetime.now(UTC),
            settlement_time_utc=settle_dt,
            raw_metadata={"slug": slug, "raw_nominee": raw_nominee, "is_nomination": is_nomination},
        )

    async def _discover_markets(
        self,
        leagues: Sequence[League],
        *,
        limit_per_query: int = 50,
    ) -> list[dict[str, Any]]:
        """Discover active Polymarket US markets via `/v1/markets` and targeted `/v1/search`."""
        client = self._get_gateway_client()
        seen_slugs: set[str] = set()
        markets: list[dict[str, Any]] = []

        def _add(m: dict[str, Any]) -> None:
            slug = str(m.get("slug", ""))
            if slug and slug not in seen_slugs and not m.get("closed", False):
                seen_slugs.add(slug)
                markets.append(m)

        want_sports = any(lg in {League.NFL, League.NBA, League.NHL, League.MLB} for lg in leagues)
        want_culture = any(
            lg in {League.OSCARS, League.GRAMMYS, League.BOX_OFFICE} for lg in leagues
        )

        # 1. Category listing (`/v1/markets?categories=sports` / `culture`)
        if want_sports:
            resp = await request_with_retry(
                client,
                "GET",
                "/v1/markets",
                rate_limiter=self._rate_limiter,
                params={"categories": "sports", "closed": "false", "limit": str(limit_per_query)},
            )
            if resp.status_code == 200:
                for m in resp.json().get("markets", []) or []:
                    _add(m)

        if want_culture:
            resp = await request_with_retry(
                client,
                "GET",
                "/v1/markets",
                rate_limiter=self._rate_limiter,
                params={"categories": "culture", "closed": "false", "limit": str(limit_per_query)},
            )
            if resp.status_code == 200:
                for m in resp.json().get("markets", []) or []:
                    _add(m)

        # 2. Targeted search per requested league (limit=50 so moneylines aren't crowded out)
        search_limit = str(max(50, int(limit_per_query)))
        for lg in leagues:
            q = _LEAGUE_SEARCH_QUERIES.get(lg)
            if not q:
                continue
            try:
                s_resp = await request_with_retry(
                    client,
                    "GET",
                    "/v1/search",
                    rate_limiter=self._rate_limiter,
                    params={"query": q, "limit": search_limit},
                )
                if s_resp.status_code == 200:
                    payload = s_resp.json()
                    for ev in payload.get("events", []) or []:
                        for m in ev.get("markets", []) or []:
                            _add(m)
                    for m in payload.get("markets", []) or []:
                        _add(m)
            except Exception as exc:
                logger.debug("Polymarket US search failed for %s: %s", q, exc)

        return markets

    async def fetch_quotes(
        self,
        leagues: Sequence[League],
        *,
        include_orderbook: bool = True,
        max_markets: int = 40,
    ) -> list[VenueQuote]:
        """Fetch live public quotes from `gateway.polymarket.us` (per-league `max_markets`)."""
        target_leagues = set(leagues)
        raw_markets = await self._discover_markets(leagues, limit_per_query=max(50, max_markets))

        # Group and prioritize candidate markets per league (near-term moneylines & winners first)
        by_league: dict[League, list[tuple[int, datetime, str, dict[str, Any]]]] = {
            lg: [] for lg in leagues
        }
        far_future = datetime.max.replace(tzinfo=UTC)

        for m in raw_markets:
            slug = str(m.get("slug", ""))
            category_str = str(m.get("category", "")).lower()
            market_type = str(m.get("marketType", "")).lower()
            start_dt = _parse_iso_utc(m.get("gameStartTime")) or far_future

            if category_str == "sports" and market_type == "moneyline":
                lg = _infer_sports_league(m)
                if lg in target_leagues:
                    by_league[lg].append((0, start_dt, "sports_ml", m))
            elif category_str == "culture":
                lg = _infer_entertainment_league(m)
                if lg in target_leagues:
                    slug_l = slug.lower()
                    if "-nom-" in slug_l:
                        prio = 2
                    elif any(tok in slug_l for tok in ("bestpic", "aoty", "bna")):
                        prio = 0
                    else:
                        prio = 1
                    by_league[lg].append((prio, start_dt, "culture", m))

        quotes: list[VenueQuote] = []
        for lg in leagues:
            candidates = sorted(by_league.get(lg, []), key=lambda item: (item[0], item[1]))
            for _, _, kind, m in candidates[:max_markets]:
                slug = str(m.get("slug", ""))
                bids: tuple[BookLevel, ...] = ()
                asks: tuple[BookLevel, ...] = ()
                bbo: dict[str, Any] | None = None
                try:
                    if include_orderbook:
                        bids, asks = await self.fetch_book(slug)
                    else:
                        bbo = await self.fetch_bbo(slug)
                except Exception as exc:
                    logger.debug("Polymarket US book/bbo fetch failed for %s: %s", slug, exc)
                    continue

                if kind == "sports_ml":
                    quotes.extend(self._parse_moneyline_quotes(m, lg, bids, asks, bbo=bbo))
                else:
                    cq = self._parse_culture_quote(m, lg, bids, asks, bbo=bbo)
                    if cq is not None:
                        quotes.append(cq)

        return quotes

    async def preview_order(
        self,
        *,
        market_slug: str,
        side: str,
        contracts: int,
        limit_price: float,
    ) -> dict[str, Any]:
        """Call signed `POST /v1/orders/preview` (non-executing dry-run validation)."""
        path = "/v1/orders/preview"
        headers = self.build_auth_headers("POST", path)
        payload = {
            "marketSlug": market_slug,
            "intent": "ORDER_INTENT_BUY_LONG" if side == "BUY_YES" else "ORDER_INTENT_BUY_SHORT",
            "type": "ORDER_TYPE_LIMIT",
            "price": {"value": f"{limit_price:.4f}", "currency": "USD"},
            "quantity": contracts,
            "tif": "TIME_IN_FORCE_GOOD_TILL_CANCEL",
        }
        resp = await request_with_retry(
            self._get_api_client(),
            "POST",
            path,
            rate_limiter=self._rate_limiter,
            json=payload,
            headers=headers,
        )
        self._check_stopgap(resp)
        resp.raise_for_status()
        return dict(resp.json())

    async def submit_limit_order(
        self,
        *,
        market_slug: str,
        side: str,
        contracts: int,
        limit_price: float,
        client_order_id: str,
        tif: str = "TIME_IN_FORCE_GOOD_TILL_CANCEL",
    ) -> dict[str, Any]:
        """Submit a live signed order to `POST /v1/orders`. Caller MUST enforce live guardrails."""
        path = "/v1/orders"
        headers = self.build_auth_headers("POST", path)
        payload = {
            "marketSlug": market_slug,
            "clientOrderId": client_order_id,
            "intent": "ORDER_INTENT_BUY_LONG" if side == "BUY_YES" else "ORDER_INTENT_BUY_SHORT",
            "type": "ORDER_TYPE_LIMIT",
            "price": {"value": f"{limit_price:.4f}", "currency": "USD"},
            "quantity": contracts,
            "tif": tif,
        }
        resp = await request_with_retry(
            self._get_api_client(),
            "POST",
            path,
            rate_limiter=self._rate_limiter,
            json=payload,
            headers=headers,
        )
        self._check_stopgap(resp)
        resp.raise_for_status()
        return dict(resp.json())

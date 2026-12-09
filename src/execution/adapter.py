"""Exchange adapter abstraction with Paper, Kalshi (REST/WS stub), and Polymarket (CLOB stub) implementations."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from src.execution.edge import FeeModel, KalshiFeeModel, PolymarketFeeModel
from src.schemas import (
    ExchangeName,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderFill,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
)

logger = logging.getLogger(__name__)


class ExchangeAdapter(ABC):
    """Unified async interface for prediction market CLOB exchanges."""

    exchange_name: ExchangeName = ExchangeName.PAPER

    def __init__(self, dry_run: bool = True, fee_model: FeeModel | None = None) -> None:
        self.dry_run = dry_run
        self.fee_model = fee_model or KalshiFeeModel()

    @property
    def has_credentials(self) -> bool:
        return False

    @abstractmethod
    async def connect(self) -> None:
        """Establish REST/WS session resources."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Cleanly close active network resources."""

    @abstractmethod
    async def fetch_event_rungs(self, event_id: str) -> list[MarketRung]:
        """Return all threshold rungs belonging to `event_id`."""

    @abstractmethod
    async def fetch_orderbook(
        self, market_id: str, event_id: str, threshold: float
    ) -> OrderbookSnapshot:
        """Fetch current L2 orderbook snapshot via REST."""

    @abstractmethod
    async def submit_order(self, order: OrderRequest) -> OrderFill:
        """Submit an order (or paper-simulate when `self.dry_run` is True)."""

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open resting order."""

    @abstractmethod
    async def cancel_all(self, event_id: str | None = None) -> int:
        """Cancel all open orders (optionally scoped to an event)."""

    @abstractmethod
    def stream_orderbook_updates(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[OrderbookSnapshot]:
        """Yield live OrderbookSnapshots across all rungs of an event."""


class PaperExchangeAdapter(ExchangeAdapter):
    """In-memory paper-trading CLOB adapter for dry-run execution and deterministic async testing."""

    exchange_name = ExchangeName.PAPER

    def __init__(
        self,
        fee_model: FeeModel | None = None,
        rungs: list[MarketRung] | None = None,
    ) -> None:
        super().__init__(dry_run=True, fee_model=fee_model or KalshiFeeModel())
        self._rungs_by_event: dict[str, list[MarketRung]] = {}
        for rung in rungs or []:
            self._rungs_by_event.setdefault(rung.event_id, []).append(rung)
        self._books: dict[str, OrderbookSnapshot] = {}
        self._queue: asyncio.Queue[OrderbookSnapshot | None] = asyncio.Queue()
        self._submitted_orders: list[OrderRequest] = []
        self._fills: list[OrderFill] = []
        self._connected = False

    def register_rungs(self, rungs: list[MarketRung]) -> None:
        for rung in rungs:
            self._rungs_by_event.setdefault(rung.event_id, []).append(rung)

    async def publish_snapshot(self, snapshot: OrderbookSnapshot) -> None:
        """Push a new orderbook snapshot into the live async stream."""
        self._books[snapshot.market_id] = snapshot
        await self._queue.put(snapshot)

    async def close_stream(self) -> None:
        """Signal end-of-stream to active WebSocket subscribers."""
        await self._queue.put(None)

    @property
    def submitted_orders(self) -> list[OrderRequest]:
        return list(self._submitted_orders)

    @property
    def fills(self) -> list[OrderFill]:
        return list(self._fills)

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def fetch_event_rungs(self, event_id: str) -> list[MarketRung]:
        return list(self._rungs_by_event.get(event_id, []))

    async def fetch_orderbook(
        self, market_id: str, event_id: str, threshold: float
    ) -> OrderbookSnapshot:
        if market_id in self._books:
            return self._books[market_id]
        return OrderbookSnapshot(
            market_id=market_id,
            event_id=event_id,
            threshold=threshold,
            bids=[],
            asks=[],
        )

    async def submit_order(self, order: OrderRequest) -> OrderFill:
        """Simulate IOC/FOK/LIMIT fill against current in-memory top-of-book liquidity."""
        self._submitted_orders.append(order)
        book = self._books.get(order.market_id)
        order_id = f"paper-{uuid.uuid4().hex[:12]}"

        if book is None:
            fill = OrderFill(
                order_id=order_id,
                client_order_id=order.client_order_id,
                event_id=order.event_id,
                market_id=order.market_id,
                threshold=order.threshold,
                side=order.side,
                status=OrderStatus.REJECTED,
                filled_quantity=0,
                average_price=order.limit_price,
                fee_usd=0.0,
                is_dry_run=True,
                reason="No orderbook liquidity available",
            )
            self._fills.append(fill)
            return fill

        levels = list(book.asks) if order.side == OrderSide.BUY_YES else list(book.bids)
        matched_qty = 0
        matched_notional = 0.0
        remaining = order.quantity
        updated_levels: list[OrderbookLevel] = []

        for lvl in levels:
            price_ok = (
                lvl.price <= order.limit_price + 1e-9
                if order.side == OrderSide.BUY_YES
                else lvl.price >= order.limit_price - 1e-9
            )
            if remaining > 0 and price_ok:
                take = min(remaining, lvl.size)
                matched_qty += take
                matched_notional += take * lvl.price
                remaining -= take
                leftover = lvl.size - take
                if leftover > 0:
                    updated_levels.append(OrderbookLevel(price=lvl.price, size=leftover))
            else:
                updated_levels.append(lvl)

        if order.order_type == OrderType.FOK and matched_qty < order.quantity:
            fill = OrderFill(
                order_id=order_id,
                client_order_id=order.client_order_id,
                event_id=order.event_id,
                market_id=order.market_id,
                threshold=order.threshold,
                side=order.side,
                status=OrderStatus.CANCELLED,
                filled_quantity=0,
                average_price=order.limit_price,
                fee_usd=0.0,
                is_dry_run=True,
                reason="FOK unfilled due to insufficient depth at limit price",
            )
            self._fills.append(fill)
            return fill

        if matched_qty == 0:
            if order.order_type == OrderType.LIMIT:
                if order.side == OrderSide.BUY_YES:
                    new_bids = [*book.bids, OrderbookLevel(price=order.limit_price, size=order.quantity)]
                    self._books[order.market_id] = book.model_copy(
                        update={"bids": new_bids, "sequence": book.sequence + 1}
                    )
                else:
                    new_asks = [*book.asks, OrderbookLevel(price=order.limit_price, size=order.quantity)]
                    self._books[order.market_id] = book.model_copy(
                        update={"asks": new_asks, "sequence": book.sequence + 1}
                    )
                fill = OrderFill(
                    order_id=order_id,
                    client_order_id=order.client_order_id,
                    event_id=order.event_id,
                    market_id=order.market_id,
                    threshold=order.threshold,
                    side=order.side,
                    status=OrderStatus.RESTING,
                    filled_quantity=0,
                    resting_quantity=order.quantity,
                    average_price=order.limit_price,
                    fee_usd=0.0,
                    is_dry_run=True,
                )
                self._fills.append(fill)
                return fill

            fill = OrderFill(
                order_id=order_id,
                client_order_id=order.client_order_id,
                event_id=order.event_id,
                market_id=order.market_id,
                threshold=order.threshold,
                side=order.side,
                status=OrderStatus.CANCELLED,
                filled_quantity=0,
                average_price=order.limit_price,
                fee_usd=0.0,
                is_dry_run=True,
                reason="No executable depth crossing limit price",
            )
            self._fills.append(fill)
            return fill

        # Update residual depth on the consumed side of the book
        resting_qty = remaining if order.order_type == OrderType.LIMIT and remaining > 0 else 0
        if order.side == OrderSide.BUY_YES:
            new_bids = (
                [*book.bids, OrderbookLevel(price=order.limit_price, size=resting_qty)]
                if resting_qty > 0
                else book.bids
            )
            self._books[order.market_id] = book.model_copy(
                update={"asks": updated_levels, "bids": new_bids, "sequence": book.sequence + 1}
            )
        else:
            new_asks = (
                [*book.asks, OrderbookLevel(price=order.limit_price, size=resting_qty)]
                if resting_qty > 0
                else book.asks
            )
            self._books[order.market_id] = book.model_copy(
                update={"bids": updated_levels, "asks": new_asks, "sequence": book.sequence + 1}
            )

        avg_price = matched_notional / matched_qty
        fee_usd = self.fee_model.total_fee_usd(avg_price, matched_qty, order.side)
        fill = OrderFill(
            order_id=order_id,
            client_order_id=order.client_order_id,
            event_id=order.event_id,
            market_id=order.market_id,
            threshold=order.threshold,
            side=order.side,
            status=OrderStatus.PARTIAL if resting_qty > 0 else OrderStatus.DRY_RUN_FILLED,
            filled_quantity=matched_qty,
            resting_quantity=resting_qty,
            average_price=avg_price,
            fee_usd=fee_usd,
            is_dry_run=True,
        )
        self._fills.append(fill)
        return fill

    async def cancel_order(self, order_id: str) -> bool:
        return True

    async def cancel_all(self, event_id: str | None = None) -> int:
        return 0

    async def stream_orderbook_updates(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[OrderbookSnapshot]:
        target_ids = {r.market_id for r in rungs}
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if not target_ids or item.market_id in target_ids:
                yield item


class KalshiCredentials(BaseModel):
    """Kalshi REST/WebSocket API credentials and endpoints."""

    model_config = ConfigDict(frozen=True)

    api_key_id: str = ""
    private_key_pem: SecretStr = Field(default=SecretStr(""))
    base_url: str = Field(default="https://api.elections.kalshi.com/trade-api/v2")
    ws_url: str = Field(default="wss://api.elections.kalshi.com/trade-api/ws/v2")

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key_id.strip() and self.private_key_pem.get_secret_value().strip())

    @classmethod
    def from_env(cls) -> KalshiCredentials:
        """Load Kalshi API credentials from environment variables."""
        api_key_id = os.environ.get("KALSHI_API_KEY_ID", "").strip()
        pem_raw = os.environ.get("KALSHI_PRIVATE_KEY_PEM", "").strip()
        if pem_raw and "\\n" in pem_raw and "\n" not in pem_raw:
            pem_raw = pem_raw.replace("\\n", "\n")

        if not pem_raw:
            key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "").strip()
            if key_path:
                pem_raw = Path(key_path).expanduser().read_text(encoding="utf-8").strip()

        base_url = (
            os.environ.get("KALSHI_BASE_URL", "").strip()
            or "https://api.elections.kalshi.com/trade-api/v2"
        )
        ws_url = (
            os.environ.get("KALSHI_WS_URL", "").strip()
            or "wss://api.elections.kalshi.com/trade-api/ws/v2"
        )
        return cls(
            api_key_id=api_key_id,
            private_key_pem=SecretStr(pem_raw),
            base_url=base_url,
            ws_url=ws_url,
        )


def _parse_kalshi_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _normalize_kalshi_threshold(floor_strike: float) -> float:
    """Normalize Kalshi `.99` hourly temperature floor strikes (e.g. >56.99°F -> >=57.0°F)."""
    frac = floor_strike - int(floor_strike)
    if abs(frac - 0.99) < 1e-4:
        return float(round(floor_strike))
    return float(floor_strike)


class KalshiAdapter(ExchangeAdapter):
    """Kalshi REST v2 adapter with live public read-only market/orderbook ingestion.

    Read-only endpoints (`GET /markets`, `GET /markets/{ticker}/orderbook`) work with zero
    authentication against Kalshi's public v2 API (supporting both the fixed-point
    `orderbook_fp` dollar schema and legacy integer-cent payloads). Order routing defaults
    strictly to `dry_run=True` and never submits live orders without explicit credentials.
    """

    exchange_name = ExchangeName.KALSHI

    def __init__(
        self,
        credentials: KalshiCredentials | None = None,
        dry_run: bool = True,
        fee_model: FeeModel | None = None,
        http_client: httpx.AsyncClient | None = None,
        poll_interval_seconds: float = 2.0,
        max_polls: int | None = None,
        http_timeout: float = 10.0,
    ) -> None:
        super().__init__(dry_run=dry_run, fee_model=fee_model or KalshiFeeModel())
        self.credentials = credentials or KalshiCredentials()
        self._external_http_client = http_client
        self._managed_http_client: httpx.AsyncClient | None = None
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.max_polls = max_polls
        self.http_timeout = float(http_timeout)
        self._connected = False
        self._seq_counter = 0

    @property
    def has_credentials(self) -> bool:
        return self.credentials.is_configured

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._managed_http_client is None or self._managed_http_client.is_closed:
            self._managed_http_client = httpx.AsyncClient(
                base_url=self.credentials.base_url.rstrip("/"),
                timeout=self.http_timeout,
                headers={"User-Agent": "pred-market-analyzer/0.1"},
            )
        return self._managed_http_client

    async def connect(self) -> None:
        self._connected = True
        self._get_client()
        logger.info(
            "KalshiAdapter connected (dry_run=%s, base_url=%s)",
            self.dry_run,
            self.credentials.base_url,
        )

    async def disconnect(self) -> None:
        self._connected = False
        if self._managed_http_client is not None and not self._managed_http_client.is_closed:
            await self._managed_http_client.aclose()
            self._managed_http_client = None

    @staticmethod
    def build_kalshi_order_payload(order: OrderRequest) -> dict[str, Any]:
        """Build Kalshi `/portfolio/orders` JSON payload from a validated OrderRequest.

        Kalshi represents shorting YES as buying NO at `no_price = 100 - yes_price_cents`.
        """
        yes_cents = max(1, min(99, round(order.limit_price * 100)))
        tif_map = {
            OrderType.IOC: "immediate_or_cancel",
            OrderType.FOK: "fill_or_kill",
            OrderType.LIMIT: "good_till_canceled",
        }
        if order.side == OrderSide.BUY_YES:
            return {
                "ticker": order.market_id,
                "client_order_id": order.client_order_id,
                "action": "buy",
                "side": "yes",
                "type": "limit",
                "count": order.quantity,
                "yes_price": yes_cents,
                "time_in_force": tif_map[order.order_type],
            }
        return {
            "ticker": order.market_id,
            "client_order_id": order.client_order_id,
            "action": "buy",
            "side": "no",
            "type": "limit",
            "count": order.quantity,
            "no_price": 100 - yes_cents,
            "time_in_force": tif_map[order.order_type],
        }

    @staticmethod
    def build_kalshi_order_v2_payload(order: OrderRequest) -> dict[str, Any]:
        """Build Kalshi Create Order (V2) `/portfolio/events/orders` JSON payload.

        Uses single-book `bid` (BUY_YES) / `ask` (SELL_YES) side and fixed-point dollar strings.
        """
        tif_map = {
            OrderType.IOC: "immediate_or_cancel",
            OrderType.FOK: "fill_or_kill",
            OrderType.LIMIT: "good_till_canceled",
        }
        return {
            "ticker": order.market_id,
            "client_order_id": order.client_order_id,
            "side": "bid" if order.side == OrderSide.BUY_YES else "ask",
            "count": f"{order.quantity:.2f}",
            "price": f"{order.limit_price:.4f}",
            "time_in_force": tif_map[order.order_type],
            "self_trade_prevention_type": "taker_at_cross",
        }

    @staticmethod
    def parse_kalshi_orderbook_message(
        msg: dict[str, Any],
        event_id: str,
        threshold: float,
        market_id: str | None = None,
        sequence: int | None = None,
    ) -> OrderbookSnapshot:
        """Convert a Kalshi orderbook payload (YES bids + NO bids) into YES bids & YES asks.

        Supports both:
        - Current v2 fixed-point dollar format: `{"orderbook_fp": {"yes_dollars": [...], "no_dollars": [...]}}`
        - Legacy integer-cent format: `{"yes": [[44, 100]], "no": [[52, 80]]}`

        On Kalshi binary markets, a resting NO bid at price `p_no` is economically identical
        to a resting YES ask at `1.0 - p_no`.
        """
        resolved_market_id = str(market_id or msg.get("market_ticker") or msg.get("ticker", ""))
        bids: list[OrderbookLevel] = []
        asks: list[OrderbookLevel] = []

        fp_body = msg.get("orderbook_fp")
        if isinstance(fp_body, dict) or "yes_dollars" in msg or "no_dollars" in msg:
            book_fp = fp_body if isinstance(fp_body, dict) else msg
            for price_raw, qty_raw in book_fp.get("yes_dollars", []) or []:
                price = round(float(price_raw), 4)
                size = int(float(qty_raw))
                if size > 0 and 0.0 <= price <= 1.0:
                    bids.append(OrderbookLevel(price=price, size=size))
            for price_raw, qty_raw in book_fp.get("no_dollars", []) or []:
                yes_ask = round(1.0 - float(price_raw), 4)
                size = int(float(qty_raw))
                if size > 0 and 0.0 <= yes_ask <= 1.0:
                    asks.append(OrderbookLevel(price=yes_ask, size=size))
        else:
            legacy_raw = msg.get("orderbook")
            legacy_body: dict[str, Any] = legacy_raw if isinstance(legacy_raw, dict) else msg
            yes_bids_raw = legacy_body.get("yes", []) or []
            no_bids_raw = legacy_body.get("no", []) or []
            bids = [
                OrderbookLevel(price=round(int(price_c) / 100.0, 4), size=int(qty))
                for price_c, qty in yes_bids_raw
                if int(qty) > 0
            ]
            asks = [
                OrderbookLevel(price=round((100 - int(price_c)) / 100.0, 4), size=int(qty))
                for price_c, qty in no_bids_raw
                if int(qty) > 0
            ]

        seq_val = int(sequence) if sequence is not None else int(msg.get("seq", 0))
        return OrderbookSnapshot(
            market_id=resolved_market_id,
            event_id=event_id,
            threshold=threshold,
            timestamp=datetime.now(UTC),
            bids=bids,
            asks=asks,
            sequence=seq_val,
        )

    async def _get_with_retry(
        self,
        path: str,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        max_attempts: int = 4,
    ) -> httpx.Response:
        """Read-only GET with bounded backoff on 429/502/503 responses."""
        client = self._get_client()
        for attempt in range(max_attempts):
            resp = await client.get(path, params=params, headers=headers)
            if resp.status_code in {429, 502, 503} and attempt + 1 < max_attempts:
                await asyncio.sleep(1.5 * (2**attempt))
                continue
            return resp
        return resp

    async def fetch_open_events_for_series(
        self, series_ticker: str, include_buckets: bool = False
    ) -> list[str]:
        """Discover currently open threshold-ladder (or daily bucket) event tickers for a Kalshi series."""
        resp = await self._get_with_retry(
            "/markets",
            params={"series_ticker": series_ticker.upper(), "status": "open", "limit": "100"},
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []

        allowed_types = {"greater", "less", "between"} if include_buckets else {"greater"}
        earliest_close_by_event: dict[str, datetime] = {}
        for m in markets:
            stype = m.get("strike_type")
            if stype not in allowed_types:
                continue
            if stype == "greater" and m.get("floor_strike") is None:
                continue
            if stype == "less" and m.get("cap_strike") is None:
                continue
            if stype == "between" and (
                m.get("floor_strike") is None or m.get("cap_strike") is None
            ):
                continue
            ev = str(m.get("event_ticker", ""))
            if not ev:
                continue
            close_dt = _parse_kalshi_iso_utc(m.get("close_time")) or datetime.max.replace(
                tzinfo=UTC
            )
            prev = earliest_close_by_event.get(ev)
            if prev is None or close_dt < prev:
                earliest_close_by_event[ev] = close_dt

        return [ev for ev, _ in sorted(earliest_close_by_event.items(), key=lambda kv: kv[1])]

    async def fetch_event_rungs(
        self, event_id: str, include_buckets: bool = False
    ) -> list[MarketRung]:
        """Fetch all open threshold (and optionally between/less bucket) rungs for `event_id`."""
        resp = await self._get_with_retry(
            "/markets",
            params={"event_ticker": event_id.upper(), "status": "open", "limit": "100"},
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []

        allowed_types = {"greater", "less", "between"} if include_buckets else {"greater"}
        rungs: list[MarketRung] = []
        for m in markets:
            stype = str(m.get("strike_type") or "")
            if stype not in allowed_types:
                continue
            cap_val: float | None = None
            if stype == "greater":
                if m.get("floor_strike") is None:
                    continue
                threshold = _normalize_kalshi_threshold(float(m["floor_strike"]))
            elif stype == "less":
                if m.get("cap_strike") is None:
                    continue
                threshold = float(m["cap_strike"])
                cap_val = threshold
            else:  # between
                if m.get("floor_strike") is None or m.get("cap_strike") is None:
                    continue
                threshold = float(m["floor_strike"])
                cap_val = float(m["cap_strike"])
            rungs.append(
                MarketRung(
                    market_id=str(m["ticker"]),
                    event_id=str(m.get("event_ticker") or event_id),
                    exchange=ExchangeName.KALSHI,
                    threshold=threshold,
                    strike_type=stype,
                    cap_threshold=cap_val,
                    open_time=_parse_kalshi_iso_utc(m.get("open_time")),
                    close_time=_parse_kalshi_iso_utc(m.get("close_time")),
                )
            )
        order_rank = {"less": 0, "between": 1, "greater": 2}
        rungs.sort(key=lambda r: (r.threshold, order_rank.get(r.strike_type, 1)))
        return rungs

    async def fetch_orderbook(
        self, market_id: str, event_id: str, threshold: float
    ) -> OrderbookSnapshot:
        """Fetch live public L2 orderbook via `GET /markets/{market_id}/orderbook`."""
        safe_market_id = quote(market_id, safe="")
        resp = await self._get_with_retry(f"/markets/{safe_market_id}/orderbook")
        resp.raise_for_status()
        self._seq_counter += 1
        return self.parse_kalshi_orderbook_message(
            resp.json(),
            event_id=event_id,
            threshold=threshold,
            market_id=market_id,
            sequence=self._seq_counter,
        )

    def _load_private_key(self) -> rsa.RSAPrivateKey:
        pem_bytes = self.credentials.private_key_pem.get_secret_value().strip().encode("utf-8")
        if not pem_bytes:
            raise PermissionError("Kalshi RSA private key PEM is empty")
        key = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(key, rsa.RSAPrivateKey):
            raise TypeError("Kalshi private key must be an RSA private key")
        return key

    def sign_request(
        self,
        method: str,
        endpoint_path: str,
        timestamp_ms: str | None = None,
    ) -> dict[str, str]:
        """Build Kalshi v2 RSA-PSS authentication headers for a REST request."""
        if not self.has_credentials:
            raise PermissionError("Kalshi credentials are not configured")
        ts_ms = timestamp_ms or str(int(time.time() * 1000))
        base_path = urlparse(self.credentials.base_url).path.rstrip("/")
        clean_endpoint = "/" + endpoint_path.split("?", 1)[0].lstrip("/")
        full_path = f"{base_path}{clean_endpoint}"
        message = f"{ts_ms}{method.upper()}{full_path}".encode()

        private_key = self._load_private_key()
        signature = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.credentials.api_key_id.strip(),
            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("ascii"),
        }

    async def fetch_balance(self) -> float:
        """Fetch available Kalshi cash balance in USD via signed GET /portfolio/balance."""
        headers = self.sign_request("GET", "/portfolio/balance")
        resp = await self._get_with_retry("/portfolio/balance", headers=headers)
        resp.raise_for_status()
        cents = float(resp.json().get("balance", 0))
        return cents / 100.0

    async def fetch_positions(self, event_id: str | None = None) -> dict[str, int]:
        """Fetch current open contract counts per market_id via signed GET /portfolio/positions."""
        headers = self.sign_request("GET", "/portfolio/positions")
        params: dict[str, str] = {"limit": "100"}
        if event_id:
            params["event_ticker"] = event_id
        resp = await self._get_with_retry("/portfolio/positions", params=params, headers=headers)
        resp.raise_for_status()
        out: dict[str, int] = {}
        for pos in resp.json().get("market_positions", []) or []:
            ticker = str(pos.get("ticker", ""))
            raw_qty = pos.get("position_fp") if pos.get("position_fp") is not None else pos.get("position", 0)
            qty = abs(int(round(float(raw_qty or 0))))
            if ticker and qty > 0:
                out[ticker] = qty
        return out

    async def fetch_resting_orders(self, event_id: str | None = None) -> dict[str, int]:
        """Fetch resting open contract counts per market_id via signed GET /portfolio/orders."""
        headers = self.sign_request("GET", "/portfolio/orders")
        params: dict[str, str] = {"status": "resting", "limit": "100"}
        if event_id:
            params["event_ticker"] = event_id
        resp = await self._get_with_retry("/portfolio/orders", params=params, headers=headers)
        resp.raise_for_status()
        out: dict[str, int] = {}
        for ord_item in resp.json().get("orders", []) or []:
            ticker = str(ord_item.get("ticker", ""))
            rem_raw = (
                ord_item.get("remaining_count_fp")
                if ord_item.get("remaining_count_fp") is not None
                else ord_item.get("remaining_count", ord_item.get("count", 0))
            )
            qty = abs(int(round(float(rem_raw or 0))))
            if ticker and qty > 0:
                out[ticker] = out.get(ticker, 0) + qty
        return out

    async def submit_order(self, order: OrderRequest) -> OrderFill:
        payload = self.build_kalshi_order_payload(order)
        if self.dry_run:
            if order.order_type == OrderType.LIMIT:
                logger.info("[DRY-RUN][Kalshi] Simulated resting maker order: %s", payload)
                return OrderFill(
                    order_id=f"kalshi-dry-{uuid.uuid4().hex[:10]}",
                    client_order_id=order.client_order_id,
                    event_id=order.event_id,
                    market_id=order.market_id,
                    threshold=order.threshold,
                    side=order.side,
                    status=OrderStatus.RESTING,
                    filled_quantity=0,
                    resting_quantity=order.quantity,
                    average_price=order.limit_price,
                    fee_usd=0.0,
                    is_dry_run=True,
                )
            fee_usd = self.fee_model.total_fee_usd(order.limit_price, order.quantity, order.side)
            logger.info("[DRY-RUN][Kalshi] Simulated order payload: %s", payload)
            return OrderFill(
                order_id=f"kalshi-dry-{uuid.uuid4().hex[:10]}",
                client_order_id=order.client_order_id,
                event_id=order.event_id,
                market_id=order.market_id,
                threshold=order.threshold,
                side=order.side,
                status=OrderStatus.DRY_RUN_FILLED,
                filled_quantity=order.quantity,
                average_price=order.limit_price,
                fee_usd=fee_usd,
                is_dry_run=True,
            )

        if not self.has_credentials:
            raise PermissionError("Kalshi live order blocked: missing Kalshi API credentials")

        v2_payload = self.build_kalshi_order_v2_payload(order)
        headers = self.sign_request("POST", "/portfolio/events/orders")
        client = self._get_client()
        resp = await client.post("/portfolio/events/orders", json=v2_payload, headers=headers)
        if resp.is_error:
            logger.error("Kalshi V2 order rejected (%s): %s | payload=%s", resp.status_code, resp.text, v2_payload)
        resp.raise_for_status()
        body = resp.json()
        data = body.get("order", body)

        fill_count = int(round(float(data.get("fill_count") or 0)))
        raw_status = str(data.get("status") or "").lower()
        rem_raw = data.get("remaining_count")
        resting_qty = (
            int(round(float(rem_raw)))
            if rem_raw is not None
            else (
                max(0, order.quantity - fill_count)
                if order.order_type == OrderType.LIMIT
                and raw_status not in {"canceled", "cancelled", "rejected"}
                else 0
            )
        )
        if fill_count >= order.quantity:
            status = OrderStatus.FILLED
            resting_qty = 0
        elif fill_count > 0:
            status = OrderStatus.PARTIAL
        elif resting_qty > 0 or raw_status == "resting":
            status = OrderStatus.RESTING
            resting_qty = max(resting_qty, order.quantity - fill_count)
        else:
            status = OrderStatus.CANCELLED

        avg_fill_raw = data.get("average_fill_price")
        avg_price = float(avg_fill_raw) if avg_fill_raw is not None else order.limit_price

        avg_fee_raw = data.get("average_fee_paid")
        fee_usd = (
            float(avg_fee_raw) * fill_count
            if avg_fee_raw is not None and fill_count > 0
            else self.fee_model.total_fee_usd(avg_price, fill_count, order.side)
        )

        return OrderFill(
            order_id=str(data.get("order_id") or order.client_order_id),
            client_order_id=str(data.get("client_order_id") or order.client_order_id),
            event_id=order.event_id,
            market_id=order.market_id,
            threshold=order.threshold,
            side=order.side,
            status=status,
            filled_quantity=fill_count,
            resting_quantity=resting_qty,
            average_price=round(min(max(avg_price, 0.0), 1.0), 4),
            fee_usd=round(fee_usd, 4),
            is_dry_run=False,
        )

    async def cancel_order(self, order_id: str) -> bool:
        if self.dry_run:
            logger.info("[DRY-RUN][Kalshi] Simulated cancel for %s", order_id)
            return True
        client = self._get_client()
        encoded_id = quote(order_id, safe="")
        for endpoint in (f"/portfolio/events/orders/{encoded_id}", f"/portfolio/orders/{encoded_id}"):
            headers = self.sign_request("DELETE", endpoint)
            resp = await client.delete(endpoint, headers=headers)
            if resp.status_code in {404, 410}:
                continue
            resp.raise_for_status()
            return True
        return False

    async def cancel_all(self, event_id: str | None = None) -> int:
        if self.dry_run:
            logger.info("[DRY-RUN][Kalshi] Simulated cancel_all (event=%s)", event_id)
            return 0
        headers = self.sign_request("GET", "/portfolio/orders")
        params: dict[str, str] = {"status": "resting", "limit": "100"}
        if event_id:
            params["event_ticker"] = event_id
        client = self._get_client()
        resp = await client.get("/portfolio/orders", params=params, headers=headers)
        resp.raise_for_status()
        orders = resp.json().get("orders", []) or []
        cancelled = 0
        for ord_item in orders:
            oid = str(ord_item.get("order_id", ""))
            if oid and await self.cancel_order(oid):
                cancelled += 1
        return cancelled

    async def stream_orderbook_updates(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[OrderbookSnapshot]:
        """Stream live Kalshi L2 orderbooks across all event rungs via public REST polling.

        Zero authentication is required for read-only orderbooks. Set `max_polls` to bound
        the session or stop via `OrderbookWebSocketClient.stop()`.
        """
        ordered_rungs = sorted(rungs, key=lambda r: r.threshold)
        polls_done = 0
        logger.info(
            "KalshiAdapter polling live public orderbooks for %d rungs (interval=%.1fs, max_polls=%s)",
            len(ordered_rungs),
            self.poll_interval_seconds,
            self.max_polls,
        )
        while self.max_polls is None or polls_done < self.max_polls:
            snapshots = await asyncio.gather(
                *(
                    self.fetch_orderbook(r.market_id, r.event_id, r.threshold)
                    for r in ordered_rungs
                )
            )
            for snap in snapshots:
                yield snap
            polls_done += 1
            if self.max_polls is not None and polls_done >= self.max_polls:
                break
            await asyncio.sleep(self.poll_interval_seconds)


class PolymarketCredentials(BaseModel):
    """Polymarket CLOB (`py-clob-client`) credentials and endpoints."""

    model_config = ConfigDict(frozen=True)

    api_key: str = ""
    api_secret: SecretStr = Field(default=SecretStr(""))
    api_passphrase: SecretStr = Field(default=SecretStr(""))
    private_key: SecretStr = Field(default=SecretStr(""))
    host: str = Field(default="https://clob.polymarket.com")
    ws_url: str = Field(default="wss://ws-subscriptions-clob.polymarket.com/ws/market")
    chain_id: int = Field(default=137)

    @property
    def is_configured(self) -> bool:
        return bool(
            self.api_key.strip()
            and self.api_secret.get_secret_value().strip()
            and self.api_passphrase.get_secret_value().strip()
            and self.private_key.get_secret_value().strip()
        )


class PolymarketAdapter(ExchangeAdapter):
    """Concrete Polymarket CLOB (`py-clob-client`) exchange adapter stub.

    Translates normalized YES orders into Polymarket CLOB token order arguments while
    defaulting strictly to `dry_run=True`.
    """

    exchange_name = ExchangeName.POLYMARKET

    def __init__(
        self,
        credentials: PolymarketCredentials | None = None,
        dry_run: bool = True,
        fee_model: FeeModel | None = None,
    ) -> None:
        super().__init__(dry_run=dry_run, fee_model=fee_model or PolymarketFeeModel())
        self.credentials = credentials or PolymarketCredentials()
        self._clob_client: Any = None

    @property
    def has_credentials(self) -> bool:
        return self.credentials.is_configured

    async def connect(self) -> None:
        logger.info(
            "PolymarketAdapter initialized (dry_run=%s, host=%s)",
            self.dry_run,
            self.credentials.host,
        )

    async def disconnect(self) -> None:
        self._clob_client = None

    @staticmethod
    def build_clob_order_args(order: OrderRequest) -> dict[str, Any]:
        """Build `py_clob_client.clob_types.OrderArgs`-compatible dictionary."""
        return {
            "token_id": order.market_id,
            "price": round(order.limit_price, 4),
            "size": float(order.quantity),
            "side": "BUY" if order.side == OrderSide.BUY_YES else "SELL",
            "order_type": order.order_type.value.upper(),
        }

    @staticmethod
    def parse_clob_book_message(
        msg: dict[str, Any],
        event_id: str,
        threshold: float,
    ) -> OrderbookSnapshot:
        """Convert a Polymarket CLOB WebSocket `book` payload into an OrderbookSnapshot."""
        market_id = str(msg.get("asset_id") or msg.get("market", ""))
        bids = [
            OrderbookLevel(price=float(lvl["price"]), size=max(1, int(float(lvl["size"]))))
            for lvl in msg.get("bids", [])
            if float(lvl.get("size", 0)) >= 1.0
        ]
        asks = [
            OrderbookLevel(price=float(lvl["price"]), size=max(1, int(float(lvl["size"]))))
            for lvl in msg.get("asks", [])
            if float(lvl.get("size", 0)) >= 1.0
        ]
        return OrderbookSnapshot(
            market_id=market_id,
            event_id=event_id,
            threshold=threshold,
            timestamp=datetime.now(UTC),
            bids=bids,
            asks=asks,
            sequence=int(msg.get("hash", 0)) if str(msg.get("hash", "")).isdigit() else 0,
        )

    async def fetch_event_rungs(self, event_id: str) -> list[MarketRung]:
        """Stub: Gamma API / CLOB market lookup for all rungs in a multi-threshold event."""
        logger.debug("PolymarketAdapter.fetch_event_rungs stub called for %s", event_id)
        return []

    async def fetch_orderbook(
        self, market_id: str, event_id: str, threshold: float
    ) -> OrderbookSnapshot:
        """Stub: `ClobClient.get_order_book(token_id)`."""
        return OrderbookSnapshot(
            market_id=market_id,
            event_id=event_id,
            threshold=threshold,
            bids=[],
            asks=[],
        )

    async def submit_order(self, order: OrderRequest) -> OrderFill:
        order_args = self.build_clob_order_args(order)
        if self.dry_run:
            fee_usd = self.fee_model.total_fee_usd(order.limit_price, order.quantity, order.side)
            logger.info("[DRY-RUN][Polymarket] Simulated CLOB order args: %s", order_args)
            return OrderFill(
                order_id=f"poly-dry-{uuid.uuid4().hex[:10]}",
                client_order_id=order.client_order_id,
                event_id=order.event_id,
                market_id=order.market_id,
                threshold=order.threshold,
                side=order.side,
                status=OrderStatus.DRY_RUN_FILLED,
                filled_quantity=order.quantity,
                average_price=order.limit_price,
                fee_usd=fee_usd,
                is_dry_run=True,
            )

        if not self.has_credentials:
            raise PermissionError("Polymarket live order blocked: missing CLOB credentials")
        raise NotImplementedError(
            "Live py-clob-client create_and_post_order call is stubbed; "
            "install extra `[polymarket]` and wire ClobClient after paper-trading validation."
        )

    async def cancel_order(self, order_id: str) -> bool:
        if self.dry_run:
            logger.info("[DRY-RUN][Polymarket] Simulated cancel for %s", order_id)
            return True
        raise NotImplementedError("Live Polymarket cancel endpoint is stubbed")

    async def cancel_all(self, event_id: str | None = None) -> int:
        if self.dry_run:
            logger.info("[DRY-RUN][Polymarket] Simulated cancel_all (event=%s)", event_id)
            return 0
        raise NotImplementedError("Live Polymarket cancel_all endpoint is stubbed")

    async def stream_orderbook_updates(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[OrderbookSnapshot]:
        """Stub async generator for Polymarket CLOB market WebSocket."""
        logger.info(
            "PolymarketAdapter WS stream stub subscribed to %d tokens at %s",
            len(rungs),
            self.credentials.ws_url,
        )
        if False:  # pragma: no cover
            yield OrderbookSnapshot(market_id="", event_id="", threshold=0.0)

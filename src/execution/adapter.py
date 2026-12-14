"""Exchange adapter abstraction with Paper, Kalshi (REST/WS stub), and Polymarket (CLOB stub) implementations."""

from __future__ import annotations

import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from src.execution.edge import FeeModel, KalshiFeeModel, PolymarketFeeModel
from src.schemas import (
    ContractType,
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

    async def warm_connection(self) -> None:
        """Pre-warm HTTP/TLS sockets ahead of market open (no-op by default)."""
        return None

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

    async def stream_orderbook_batches(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[list[OrderbookSnapshot]]:
        """Yield batches of concurrent OrderbookSnapshots (defaults to 1-element batches)."""
        async for snap in self.stream_orderbook_updates(rungs):
            yield [snap]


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
        if order.side == OrderSide.BUY_YES:
            self._books[order.market_id] = book.model_copy(
                update={"asks": updated_levels, "sequence": book.sequence + 1}
            )
        else:
            self._books[order.market_id] = book.model_copy(
                update={"bids": updated_levels, "sequence": book.sequence + 1}
            )

        avg_price = matched_notional / matched_qty
        fee_usd = self.fee_model.total_fee_usd(avg_price, matched_qty, order.side)
        fill = OrderFill(
            order_id=order_id,
            client_order_id=order.client_order_id,
            event_id=order.event_id,
            market_id=order.market_id,
            threshold=order.threshold,
            contract_type=order.contract_type,
            upper_threshold=order.upper_threshold,
            side=order.side,
            status=OrderStatus.DRY_RUN_FILLED,
            filled_quantity=matched_qty,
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
                limits=httpx.Limits(
                    max_connections=32,
                    max_keepalive_connections=16,
                    keepalive_expiry=60.0,
                ),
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

    async def warm_connection(self) -> None:
        """Pre-establish TCP+TLS keep-alive socket with Kalshi before `:00` open."""
        client = self._get_client()
        try:
            await client.get("/exchange/status")
            logger.debug("KalshiAdapter HTTP/TLS connection warmed")
        except Exception as exc:
            logger.debug("KalshiAdapter warm_connection probe failed (non-fatal): %s", exc)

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

    @classmethod
    def apply_kalshi_ws_message(
        cls,
        raw_message: dict[str, Any],
        current_snapshot: OrderbookSnapshot | None,
        event_id: str,
        threshold: float,
        market_id: str | None = None,
    ) -> OrderbookSnapshot | None:
        """Apply a Kalshi WebSocket v2 `orderbook_snapshot` or `orderbook_delta` message.

        Supports both fixed-point dollar fields (`price_dollars`, `delta_fp`) and legacy
        integer-cent fields (`price`, `delta`). A delta on `side == "no"` updates the
        corresponding YES ask level at `1.0 - price`.
        """
        msg_type = str(raw_message.get("type", "")).lower()
        body_raw = raw_message.get("msg")
        body: dict[str, Any] = body_raw if isinstance(body_raw, dict) else raw_message
        seq_raw = raw_message.get("seq", body.get("seq"))
        seq_val = int(seq_raw) if seq_raw is not None else None
        resolved_market_id = str(
            market_id or body.get("market_ticker") or body.get("ticker") or ""
        )

        if msg_type == "orderbook_snapshot":
            return cls.parse_kalshi_orderbook_message(
                body,
                event_id=event_id,
                threshold=threshold,
                market_id=resolved_market_id,
                sequence=seq_val,
            )

        if msg_type != "orderbook_delta":
            return None

        base = current_snapshot or OrderbookSnapshot(
            market_id=resolved_market_id,
            event_id=event_id,
            threshold=threshold,
            bids=[],
            asks=[],
            sequence=0,
        )
        side = str(body.get("side", "")).lower()
        if side not in {"yes", "no"}:
            return None

        if "price_dollars" in body and body["price_dollars"] is not None:
            raw_price = float(body["price_dollars"])
        elif "price" in body and body["price"] is not None:
            p_val = float(body["price"])
            raw_price = p_val / 100.0 if p_val > 1.0 else p_val
        else:
            return None

        if "delta_fp" in body and body["delta_fp"] is not None:
            delta_qty = int(round(float(body["delta_fp"])))
        elif "delta" in body and body["delta"] is not None:
            delta_qty = int(round(float(body["delta"])))
        else:
            return None

        target_price = round(raw_price if side == "yes" else (1.0 - raw_price), 4)
        if not (0.0 <= target_price <= 1.0):
            return None

        is_bid = side == "yes"
        levels = list(base.bids if is_bid else base.asks)
        existing_size = 0
        remaining_levels: list[OrderbookLevel] = []
        for lvl in levels:
            if abs(lvl.price - target_price) <= 1e-6:
                existing_size = lvl.size
            else:
                remaining_levels.append(lvl)

        new_size = existing_size + delta_qty
        if new_size > 0:
            remaining_levels.append(OrderbookLevel(price=target_price, size=new_size))

        return OrderbookSnapshot(
            market_id=resolved_market_id or base.market_id,
            event_id=event_id,
            threshold=threshold,
            timestamp=datetime.now(UTC),
            bids=remaining_levels if is_bid else list(base.bids),
            asks=remaining_levels if not is_bid else list(base.asks),
            sequence=seq_val if seq_val is not None else (base.sequence + 1),
        )

    async def fetch_open_events_for_series(
        self,
        series_ticker: str,
        include_brackets: bool = False,
    ) -> list[str]:
        """Discover currently open threshold-ladder (or bracket) event tickers for a series."""
        client = self._get_client()
        resp = await client.get(
            "/markets",
            params={"series_ticker": series_ticker.upper(), "status": "open", "limit": "100"},
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []

        allowed_types = {"greater", "between", "less"} if include_brackets else {"greater"}
        earliest_close_by_event: dict[str, datetime] = {}
        for m in markets:
            if str(m.get("strike_type", "")).lower() not in allowed_types:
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
        self,
        event_id: str,
        include_brackets: bool = False,
    ) -> list[MarketRung]:
        """Fetch open threshold rungs (and optionally range brackets) for `event_id`."""
        client = self._get_client()
        resp = await client.get(
            "/markets",
            params={"event_ticker": event_id.upper(), "status": "open", "limit": "100"},
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []

        rungs: list[MarketRung] = []
        for m in markets:
            strike_type = str(m.get("strike_type", "")).lower()
            floor_s = m.get("floor_strike")
            cap_s = m.get("cap_strike")

            if strike_type == "greater" and floor_s is not None:
                threshold = _normalize_kalshi_threshold(float(floor_s))
                contract_type = ContractType.AT_OR_ABOVE
                upper_threshold: float | None = None
            elif (
                include_brackets
                and strike_type == "between"
                and floor_s is not None
                and cap_s is not None
            ):
                threshold = float(floor_s)
                contract_type = ContractType.BETWEEN
                upper_threshold = float(cap_s)
            elif include_brackets and strike_type == "less" and cap_s is not None:
                threshold = float(cap_s)
                contract_type = ContractType.AT_OR_BELOW
                upper_threshold = float(cap_s)
            else:
                continue

            rungs.append(
                MarketRung(
                    market_id=str(m["ticker"]),
                    event_id=str(m.get("event_ticker") or event_id),
                    exchange=ExchangeName.KALSHI,
                    threshold=threshold,
                    contract_type=contract_type,
                    upper_threshold=upper_threshold,
                    open_time=_parse_kalshi_iso_utc(m.get("open_time")),
                    close_time=_parse_kalshi_iso_utc(m.get("close_time")),
                )
            )
        rungs.sort(key=lambda r: (r.threshold, r.upper_threshold or r.threshold))
        return rungs

    async def fetch_orderbook(
        self, market_id: str, event_id: str, threshold: float
    ) -> OrderbookSnapshot:
        """Fetch live public L2 orderbook via `GET /markets/{market_id}/orderbook`."""
        client = self._get_client()
        safe_market_id = quote(market_id, safe="")
        resp = await client.get(f"/markets/{safe_market_id}/orderbook")
        resp.raise_for_status()
        self._seq_counter += 1
        return self.parse_kalshi_orderbook_message(
            resp.json(),
            event_id=event_id,
            threshold=threshold,
            market_id=market_id,
            sequence=self._seq_counter,
        )

    async def submit_order(self, order: OrderRequest) -> OrderFill:
        payload = self.build_kalshi_order_payload(order)
        if self.dry_run:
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
        raise NotImplementedError(
            "Live Kalshi RSA-signed POST /portfolio/orders transport is stubbed; "
            "wire your signed httpx client after verifying paper-trading telemetry."
        )

    async def cancel_order(self, order_id: str) -> bool:
        if self.dry_run:
            logger.info("[DRY-RUN][Kalshi] Simulated cancel for %s", order_id)
            return True
        raise NotImplementedError("Live Kalshi cancel endpoint is stubbed")

    async def cancel_all(self, event_id: str | None = None) -> int:
        if self.dry_run:
            logger.info("[DRY-RUN][Kalshi] Simulated cancel_all (event=%s)", event_id)
            return 0
        raise NotImplementedError("Live Kalshi batch cancel endpoint is stubbed")

    async def stream_orderbook_batches(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[list[OrderbookSnapshot]]:
        """Stream live Kalshi L2 orderbook batches across all event rungs concurrently.

        Yielding the full poll batch at once allows `OpeningQuoteSniper.on_orderbook_batch`
        to evaluate all rungs and submit triggered IOC orders in parallel via `asyncio.gather`.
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
            snapshots = list(
                await asyncio.gather(
                    *(
                        self.fetch_orderbook(r.market_id, r.event_id, r.threshold)
                        for r in ordered_rungs
                    )
                )
            )
            if snapshots:
                yield snapshots
            polls_done += 1
            if self.max_polls is not None and polls_done >= self.max_polls:
                break
            await asyncio.sleep(self.poll_interval_seconds)

    async def stream_orderbook_updates(
        self, rungs: list[MarketRung]
    ) -> AsyncIterator[OrderbookSnapshot]:
        """Stream live Kalshi L2 orderbooks across all event rungs via public REST polling.

        Zero authentication is required for read-only orderbooks. Set `max_polls` to bound
        the session or stop via `OrderbookWebSocketClient.stop()`.
        """
        async for batch in self.stream_orderbook_batches(rungs):
            for snap in batch:
                yield snap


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

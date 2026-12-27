"""Shared async rate-limiting, retry/backoff, and VenueConnector base class."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from arbitrage.schemas import AuthStatus, League, VenueQuote

logger = logging.getLogger(__name__)


class AsyncTokenBucket:
    """Async token-bucket rate limiter to keep public & authenticated reads polite."""

    def __init__(self, rate_per_sec: float, burst: float | None = None) -> None:
        if rate_per_sec <= 0.0:
            raise ValueError("rate_per_sec must be > 0")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(burst if burst is not None else max(1.0, rate_per_sec))
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait_seconds = (tokens - self._tokens) / self.rate_per_sec
                await asyncio.sleep(wait_seconds)


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    rate_limiter: AsyncTokenBucket | None = None,
    max_retries: int = 3,
    base_backoff_seconds: float = 0.5,
    **kwargs: Any,
) -> httpx.Response:
    """Execute async HTTP request with token-bucket throttling and 429/503 exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            await rate_limiter.acquire()
        try:
            resp = await client.request(method, url, **kwargs)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            delay = base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.2)
            logger.debug(
                "HTTP %s %s network error (%s); retrying in %.2fs", method, url, exc, delay
            )
            await asyncio.sleep(delay)
            continue

        if resp.status_code in {429, 503} and attempt < max_retries:
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                delay = min(float(retry_after), 10.0)
            else:
                delay = base_backoff_seconds * (2**attempt) + random.uniform(0.05, 0.35)
            logger.debug(
                "HTTP %s %s returned %d; backing off %.2fs (attempt %d/%d)",
                method,
                url,
                resp.status_code,
                delay,
                attempt + 1,
                max_retries,
            )
            await asyncio.sleep(delay)
            continue

        return resp

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Exhausted retries for {method} {url}")


class VenueConnector(ABC):
    """Abstract async venue connector with lifecycle, auth check, and quote ingestion."""

    venue_name: str = "unknown"

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.disconnect()

    @abstractmethod
    async def connect(self) -> None:
        """Initialize HTTP clients and resources."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Close HTTP clients and release resources."""

    @abstractmethod
    async def verify_auth(self) -> AuthStatus:
        """Non-destructive check of credentials and API reachability."""

    @abstractmethod
    async def fetch_quotes(
        self,
        leagues: Sequence[League],
        *,
        include_orderbook: bool = False,
    ) -> list[VenueQuote]:
        """Fetch live executable quotes for the requested leagues."""

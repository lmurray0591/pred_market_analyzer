"""Async WebSocket orderbook listener and market-implied CDF reconstruction across event rungs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import numpy as np

from src.execution.adapter import ExchangeAdapter
from src.models.base import enforce_monotone_survival, survival_to_pmf
from src.schemas import (
    CrossRungArbitrage,
    MarketImpliedCDF,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
)

logger = logging.getLogger(__name__)

SnapshotCallback = Callable[[OrderbookSnapshot], Awaitable[None]]
BatchSnapshotCallback = Callable[[list[OrderbookSnapshot]], Awaitable[None]]
CDFCallback = Callable[[MarketImpliedCDF], Awaitable[None]]


class EventOrderbookState:
    """Maintains live L2 orderbooks across all rungs of an event and derives the market-implied CDF."""

    def __init__(self, event_id: str, rungs: list[MarketRung]) -> None:
        self.event_id = event_id
        self._rungs_sorted = sorted(rungs, key=lambda r: r.threshold)
        self._rungs_by_id = {r.market_id: r for r in self._rungs_sorted}
        self._snapshots: dict[str, OrderbookSnapshot] = {}

    @property
    def rungs(self) -> list[MarketRung]:
        return list(self._rungs_sorted)

    @property
    def snapshots(self) -> dict[str, OrderbookSnapshot]:
        return dict(self._snapshots)

    def update_snapshot(self, snapshot: OrderbookSnapshot) -> None:
        """Apply a full L2 snapshot for one rung."""
        if snapshot.event_id != self.event_id:
            raise ValueError(
                f"Snapshot event_id '{snapshot.event_id}' does not match '{self.event_id}'"
            )
        self._snapshots[snapshot.market_id] = snapshot

    def apply_level_delta(
        self,
        market_id: str,
        side: str,
        price: float,
        new_size: int,
        timestamp: datetime | None = None,
    ) -> OrderbookSnapshot:
        """Apply an incremental price-level update (`new_size == 0` removes the level)."""
        if market_id not in self._rungs_by_id:
            raise KeyError(f"Unknown market_id '{market_id}' for event '{self.event_id}'")

        rung = self._rungs_by_id[market_id]
        prev = self._snapshots.get(
            market_id,
            OrderbookSnapshot(
                market_id=market_id,
                event_id=self.event_id,
                threshold=rung.threshold,
                bids=[],
                asks=[],
            ),
        )
        side_norm = side.lower()
        if side_norm not in {"bid", "ask"}:
            raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")

        levels = list(prev.bids if side_norm == "bid" else prev.asks)
        filtered = [lvl for lvl in levels if abs(lvl.price - price) > 1e-9]
        if new_size > 0:
            filtered.append(OrderbookLevel(price=price, size=new_size))

        updated = prev.model_copy(
            update={
                "bids": filtered if side_norm == "bid" else list(prev.bids),
                "asks": filtered if side_norm == "ask" else list(prev.asks),
                "timestamp": timestamp or datetime.now(UTC),
                "sequence": prev.sequence + 1,
            }
        )
        # Re-validate sorting via constructor
        validated = OrderbookSnapshot.model_validate(updated.model_dump())
        self._snapshots[market_id] = validated
        return validated

    def reconstruct_market_implied_cdf(self, now: datetime | None = None) -> MarketImpliedCDF:
        """Reconstruct market-implied survival bounds P(Y >= T) across all sorted event rungs.

        - `bid_survival` gives executable lower-bound implied survival probabilities.
        - `ask_survival` gives executable upper-bound implied survival probabilities.
        - `mid_survival` & `implied_pmf` are monotone-projected diagnostic estimates ONLY
          (never used for trade edge triggers).
        - Detects cross-rung vertical arbitrage where ask(T_high) < bid(T_low).
        """
        thresholds: list[float] = []
        market_ids: list[str] = []
        bid_surv: list[float | None] = []
        ask_surv: list[float | None] = []
        raw_mids: list[float | None] = []
        latest_ts: datetime | None = None

        for rung in self._rungs_sorted:
            thresholds.append(rung.threshold)
            market_ids.append(rung.market_id)
            snap = self._snapshots.get(rung.market_id)
            if snap is None:
                bid_surv.append(None)
                ask_surv.append(None)
                raw_mids.append(None)
                continue

            if latest_ts is None or snap.timestamp > latest_ts:
                latest_ts = snap.timestamp
            bid_surv.append(snap.best_bid)
            ask_surv.append(snap.best_ask)
            if snap.midpoint is not None:
                raw_mids.append(snap.midpoint)
            elif snap.best_bid is not None:
                raw_mids.append(snap.best_bid)
            elif snap.best_ask is not None:
                raw_mids.append(snap.best_ask)
            else:
                raw_mids.append(None)

        # Project present midpoints onto non-increasing survival cone for diagnostics
        present_indices = [i for i, val in enumerate(raw_mids) if val is not None]
        mid_surv: list[float | None] = [None] * len(thresholds)
        implied_pmf: list[float] | None = None

        if present_indices:
            vals = np.array([raw_mids[i] for i in present_indices], dtype=np.float64)
            projected = enforce_monotone_survival(vals)
            for idx, p in zip(present_indices, projected.tolist(), strict=True):
                mid_surv[idx] = p
            if len(present_indices) == len(thresholds):
                implied_pmf = survival_to_pmf(projected, enforce_monotone=False).tolist()

        # Detect cross-rung monotonicity arbitrage: bid(T_high) > ask(T_low) for T_low < T_high
        # Buying YES at T_low and selling YES at T_high locks in bid(T_high) - ask(T_low) >= 0.
        arbs: list[CrossRungArbitrage] = []
        for i in range(len(thresholds)):
            a_low = ask_surv[i]
            if a_low is None:
                continue
            for j in range(i + 1, len(thresholds)):
                b_high = bid_surv[j]
                if b_high is not None and b_high > a_low + 1e-9:
                    arbs.append(
                        CrossRungArbitrage(
                            lower_market_id=market_ids[i],
                            lower_threshold=thresholds[i],
                            lower_best_ask=a_low,
                            higher_market_id=market_ids[j],
                            higher_threshold=thresholds[j],
                            higher_best_bid=b_high,
                            gross_lock_in=round(b_high - a_low, 6),
                        )
                    )

        return MarketImpliedCDF(
            event_id=self.event_id,
            timestamp=latest_ts or now or datetime.now(UTC),
            thresholds=thresholds,
            market_ids=market_ids,
            bid_survival=bid_surv,
            ask_survival=ask_surv,
            mid_survival=mid_surv,
            implied_pmf=implied_pmf,
            arbitrage_violations=arbs,
        )


class OrderbookWebSocketClient:
    """Async orderbook stream subscriber across all threshold rungs of an active event."""

    def __init__(
        self,
        adapter: ExchangeAdapter,
        event_id: str,
        rungs: list[MarketRung],
        on_snapshot: SnapshotCallback | None = None,
        on_batch: BatchSnapshotCallback | None = None,
        on_cdf_update: CDFCallback | None = None,
    ) -> None:
        self.adapter = adapter
        self.event_id = event_id
        self.rungs = sorted(rungs, key=lambda r: r.threshold)
        self.state = EventOrderbookState(event_id=event_id, rungs=self.rungs)
        self._on_snapshot = on_snapshot
        self._on_batch = on_batch
        self._on_cdf_update = on_cdf_update
        self._stop_event = asyncio.Event()
        self._updates_processed = 0

    @property
    def updates_processed(self) -> int:
        return self._updates_processed

    def stop(self) -> None:
        """Signal the streaming loop to terminate cleanly."""
        self._stop_event.set()

    async def listen(self, timeout_seconds: float | None = None) -> MarketImpliedCDF:
        """Subscribe to live orderbook updates across all event rungs until stopped or EOF."""
        self._stop_event.clear()

        async def _consume() -> None:
            async for batch in self.adapter.stream_orderbook_batches(self.rungs):
                if self._stop_event.is_set():
                    break
                if not batch:
                    continue
                for snapshot in batch:
                    self.state.update_snapshot(snapshot)
                    self._updates_processed += 1

                if self._on_batch is not None:
                    await self._on_batch(batch)
                elif self._on_snapshot is not None:
                    for snapshot in batch:
                        if self._stop_event.is_set():
                            break
                        await self._on_snapshot(snapshot)

                if self._on_cdf_update is not None:
                    latest_ts = max(s.timestamp for s in batch)
                    cdf = self.state.reconstruct_market_implied_cdf(now=latest_ts)
                    await self._on_cdf_update(cdf)

        if timeout_seconds is not None:
            try:
                await asyncio.wait_for(_consume(), timeout=timeout_seconds)
            except TimeoutError:
                logger.info(
                    "OrderbookWebSocketClient listen window elapsed (%.2fs) for %s",
                    timeout_seconds,
                    self.event_id,
                )
        else:
            await _consume()

        return self.state.reconstruct_market_implied_cdf()

"""Opening-Quote Sniper engine: pre-cached inference before :00 + instant IOC/limit execution."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from src.data.features import LiveSensorReading
from src.execution.adapter import ExchangeAdapter
from src.execution.edge import EdgeCalculator
from src.execution.risk import RiskCheckResult, RiskManager
from src.execution.ws_client import OrderbookWebSocketClient
from src.models.base import BaseLadderModel
from src.models.benchmark_feed import BenchmarkDistributionAdapter
from src.models.ensemble import LogOddsEnsemble
from src.schemas import (
    EdgeSignal,
    ForecastDistribution,
    MarketImpliedCDF,
    MarketRung,
    OrderbookSnapshot,
    OrderFill,
    OrderRequest,
    SniperConfig,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CachedEventForecast:
    """Pre-computed model inference cached before market open for zero-latency quote sniping."""

    event_id: str
    open_time: datetime
    rungs: tuple[MarketRung, ...]
    distribution: ForecastDistribution
    cached_at: datetime
    observation_time: datetime | None = None
    live_temp_f: float | None = None


@dataclass(frozen=True)
class SniperDecision:
    """Structured audit record for every incoming quote processed on the hot path."""

    event_id: str
    market_id: str
    threshold: float
    signal: EdgeSignal | None
    risk_result: RiskCheckResult | None
    fill: OrderFill | None
    reason: str | None = None


@dataclass(frozen=True)
class SniperRunSummary:
    """Result returned when an event sniping session completes."""

    event_id: str
    updates_processed: int
    decisions: list[SniperDecision]
    fills: list[OrderFill]
    final_cdf: MarketImpliedCDF
    kill_switch_triggered: bool


class OpeningQuoteSniper:
    """Async opening-quote sniper with pre-cached inference and strict risk guardrails.

    Workflow around each hourly `:00` open:
    1. Right before open (`open_time - precache_lead_seconds`), run the full forecasting
       pipeline (Ladder XGB + PyTorch MLP + External Benchmark -> LogOddsEnsemble) and
       store the resulting ForecastDistribution in memory.
    2. Subscribe via OrderbookWebSocketClient to all threshold rungs of the event.
    3. On every initial market-maker quote, evaluate net edge strictly against best ask
       (longs) or best bid (shorts) minus taker fees, check lot caps and daily max-loss
       kill switch, and immediately fire an IOC/limit order when edge >= min_net_edge.
    """

    def __init__(
        self,
        adapter: ExchangeAdapter,
        config: SniperConfig | None = None,
        edge_calculator: EdgeCalculator | None = None,
        risk_manager: RiskManager | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or SniperConfig()
        self.adapter = adapter

        # Hard safety gate: prevent accidental live execution without credentials + confirmation
        self.config.validate_live_authorization(has_credentials=adapter.has_credentials)
        if not self.config.is_dry_run and adapter.dry_run:
            raise ValueError("SniperConfig is LIVE, but ExchangeAdapter is configured with dry_run=True")

        self.edge_calculator = edge_calculator or EdgeCalculator(
            fee_model=adapter.fee_model,
            risk_limits=self.config.risk_limits,
        )
        self.risk_manager = risk_manager or RiskManager(limits=self.config.risk_limits)
        self._clock = clock or (lambda: datetime.now(UTC))

        self._forecast_cache: dict[str, CachedEventForecast] = {}
        self._decisions: list[SniperDecision] = []
        self._fills: list[OrderFill] = []
        self._inflight_lock = asyncio.Lock()

    @property
    def cached_events(self) -> list[str]:
        return list(self._forecast_cache.keys())

    @property
    def decisions(self) -> list[SniperDecision]:
        return list(self._decisions)

    @property
    def fills(self) -> list[OrderFill]:
        return list(self._fills)

    def get_cached_forecast(self, event_id: str) -> CachedEventForecast | None:
        return self._forecast_cache.get(event_id)

    def precache_forecast(
        self,
        event_id: str,
        rungs: list[MarketRung],
        open_time: datetime,
        distribution: ForecastDistribution,
        observation_time: datetime | None = None,
        live_temp_f: float | None = None,
    ) -> CachedEventForecast:
        """Cache a pre-computed ForecastDistribution ahead of market open."""
        if distribution.event_id != event_id:
            raise ValueError(
                f"ForecastDistribution event_id '{distribution.event_id}' != '{event_id}'"
            )
        entry = CachedEventForecast(
            event_id=event_id,
            open_time=open_time,
            rungs=tuple(sorted(rungs, key=lambda r: r.threshold)),
            distribution=distribution,
            cached_at=self._clock(),
            observation_time=observation_time,
            live_temp_f=live_temp_f,
        )
        self._forecast_cache[event_id] = entry
        logger.info(
            "Pre-cached forecast for %s (%d rungs, open=%s, dry_run=%s)",
            event_id,
            len(rungs),
            open_time.isoformat(),
            self.config.is_dry_run,
        )
        return entry

    def invalidate_forecast(self, event_id: str) -> bool:
        """Remove a stale cached forecast (e.g., when a late :55 METAR or SPECI arrives)."""
        return self._forecast_cache.pop(event_id, None) is not None

    async def refresh_if_newer_observation(
        self,
        event_id: str,
        new_reading: LiveSensorReading,
        forecast_factory: Callable[[LiveSensorReading], ForecastDistribution],
        min_temp_delta_f: float = 0.3,
    ) -> bool:
        """Atomically refresh a cached forecast if a newer 5-min ASOS / SPECI reading arrives.

        Triggers refresh when `new_reading.observed_at` is strictly newer than the cached
        `observation_time` AND either no previous temperature was cached or the temperature
        shifted by at least `min_temp_delta_f` (or `min_temp_delta_f <= 0`).
        """
        async with self._inflight_lock:
            cached = self._forecast_cache.get(event_id)
            if cached is None:
                return False
            if (
                cached.observation_time is not None
                and new_reading.observed_at <= cached.observation_time
            ):
                return False
            if (
                cached.live_temp_f is not None
                and min_temp_delta_f > 0.0
                and abs(new_reading.actual_value - cached.live_temp_f) < min_temp_delta_f - 1e-9
            ):
                return False

            updated_dist = forecast_factory(new_reading)
            self._forecast_cache[event_id] = CachedEventForecast(
                event_id=cached.event_id,
                open_time=cached.open_time,
                rungs=cached.rungs,
                distribution=updated_dist,
                cached_at=self._clock(),
                observation_time=new_reading.observed_at,
                live_temp_f=new_reading.actual_value,
            )
            logger.info(
                "Refreshed cached forecast for %s on newer observation %s (%.2f°F)",
                event_id,
                new_reading.observed_at.isoformat(),
                new_reading.actual_value,
            )
            return True

    def precache_from_pipeline(
        self,
        event_id: str,
        rungs: list[MarketRung],
        open_time: datetime,
        feature_vector: np.ndarray,
        reference_value: float,
        ladder_model: BaseLadderModel,
        nn_model: BaseLadderModel,
        benchmark_adapter: BenchmarkDistributionAdapter,
        ensemble: LogOddsEnsemble,
    ) -> CachedEventForecast:
        """Run all 3 component models + LogOddsEnsemble and cache the blended distribution."""
        now = self._clock()
        dist_ladder = ladder_model.predict_distribution(
            feature_vector,
            event_id=event_id,
            reference_value=reference_value,
            generated_at=now,
        )
        dist_nn = nn_model.predict_distribution(
            feature_vector,
            event_id=event_id,
            reference_value=reference_value,
            generated_at=now,
        )
        dist_benchmark = benchmark_adapter.to_distribution(
            event_id=event_id,
            reference_value=reference_value,
            deltas=ladder_model.deltas,
            generated_at=now,
        )
        blended = ensemble.blend_distributions(
            {
                "ladder": dist_ladder,
                "nn": dist_nn,
                "benchmark": dist_benchmark,
            },
            generated_at=now,
        )
        return self.precache_forecast(
            event_id=event_id,
            rungs=rungs,
            open_time=open_time,
            distribution=blended,
        )

    async def wait_and_precache_before_open(
        self,
        event_id: str,
        rungs: list[MarketRung],
        open_time: datetime,
        forecast_factory: Callable[[], ForecastDistribution],
    ) -> CachedEventForecast:
        """Sleep until `open_time - precache_lead_seconds`, compute forecast, and warm sockets."""
        now = self._clock()
        lead_seconds = self.config.precache_lead_seconds
        wait_sec = (open_time - now).total_seconds() - lead_seconds
        if wait_sec > 0:
            logger.info(
                "Sleeping %.2fs before pre-caching %s (lead=%.1fs before open)",
                wait_sec,
                event_id,
                lead_seconds,
            )
            await asyncio.sleep(wait_sec)
        distribution = forecast_factory()
        entry = self.precache_forecast(
            event_id=event_id,
            rungs=rungs,
            open_time=open_time,
            distribution=distribution,
        )
        await self.adapter.warm_connection()
        return entry

    async def on_orderbook_batch(
        self, snapshots: list[OrderbookSnapshot]
    ) -> list[SniperDecision]:
        """Hot-path batch handler: evaluates all rungs and submits triggered IOCs in parallel.

        Highest-edge rungs are sized and reserved first under `_inflight_lock` so shared
        event notional and correlated PMF caps are strictly respected without blocking
        across HTTP/WebSocket round-trips.
        """
        if not snapshots:
            return []

        immediate_decisions: list[SniperDecision] = []
        candidates: list[tuple[OrderbookSnapshot, CachedEventForecast, EdgeSignal]] = []

        for snapshot in snapshots:
            cached = self._forecast_cache.get(snapshot.event_id)
            if cached is None:
                immediate_decisions.append(
                    SniperDecision(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        signal=None,
                        risk_result=None,
                        fill=None,
                        reason="No pre-cached forecast available for event",
                    )
                )
                continue

            signal = self.edge_calculator.evaluate_rung_contract(snapshot, cached.distribution)
            if signal is None:
                immediate_decisions.append(
                    SniperDecision(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        signal=None,
                        risk_result=None,
                        fill=None,
                        reason="Executable net edge below threshold, invalid book, or unmatched strike",
                    )
                )
                continue

            candidates.append((snapshot, cached, signal))

        self._decisions.extend(immediate_decisions)
        if not candidates:
            return immediate_decisions

        # Prioritize highest Fractional Kelly score first when allocating shared event/rung caps
        def _kelly_score(sig: EdgeSignal) -> float:
            denom = 1.0 - (sig.contract_cost_usd + sig.fee_per_contract)
            if denom <= 1e-6:
                return sig.net_edge
            return sig.net_edge / max(1e-6, denom)

        candidates.sort(key=lambda item: _kelly_score(item[2]), reverse=True)

        approved_batch: list[tuple[OrderbookSnapshot, EdgeSignal, RiskCheckResult, OrderRequest]] = (
            []
        )
        rejected_decisions: list[SniperDecision] = []

        async with self._inflight_lock:
            now = self._clock()
            for snapshot, cached, signal in candidates:
                risk_res = self.risk_manager.check_and_size(
                    signal=signal,
                    market_open_time=cached.open_time,
                    now=now,
                    distribution=cached.distribution,
                )
                if not risk_res.approved:
                    rejected_decisions.append(
                        SniperDecision(
                            event_id=snapshot.event_id,
                            market_id=snapshot.market_id,
                            threshold=snapshot.threshold,
                            signal=signal,
                            risk_result=risk_res,
                            fill=None,
                            reason=risk_res.reason,
                        )
                    )
                    continue

                order = OrderRequest(
                    client_order_id=f"snipe-{uuid.uuid4().hex[:12]}",
                    event_id=signal.event_id,
                    market_id=signal.market_id,
                    threshold=signal.threshold,
                    contract_type=signal.contract_type,
                    upper_threshold=signal.upper_threshold,
                    side=signal.side,
                    limit_price=signal.effective_limit_price,
                    quantity=risk_res.approved_quantity,
                    order_type=self.config.order_type,
                    expected_net_edge=signal.net_edge,
                    model_prob=signal.model_prob,
                    timestamp=now,
                )
                self.risk_manager.reserve_order(order, fee_per_contract=signal.fee_per_contract)
                approved_batch.append((snapshot, signal, risk_res, order))

        self._decisions.extend(rejected_decisions)
        if not approved_batch:
            return immediate_decisions + rejected_decisions

        # Submit all approved IOC orders concurrently outside _inflight_lock
        raw_results = await asyncio.gather(
            *(self.adapter.submit_order(order) for _, _, _, order in approved_batch),
            return_exceptions=True,
        )

        submitted_decisions: list[SniperDecision] = []
        async with self._inflight_lock:
            for (snapshot, signal, risk_res, order), res in zip(
                approved_batch, raw_results, strict=True
            ):
                if isinstance(res, BaseException):
                    self.risk_manager.release_reservation(order.client_order_id)
                    logger.error(
                        "Order submission failed for %s (%s): %s",
                        order.market_id,
                        order.client_order_id,
                        res,
                    )
                    submitted_decisions.append(
                        SniperDecision(
                            event_id=snapshot.event_id,
                            market_id=snapshot.market_id,
                            threshold=snapshot.threshold,
                            signal=signal,
                            risk_result=risk_res,
                            fill=None,
                            reason=f"Order submission error: {res}",
                        )
                    )
                    continue

                fill = res
                self.risk_manager.settle_reservation(order.client_order_id, fill)
                self._fills.append(fill)

                logger.info(
                    "[%s] Sniped %s (%s >= %.2f): qty=%d @ %.2f | model=%.3f | net_edge=+%.3f | fee=$%.2f",
                    "DRY-RUN" if fill.is_dry_run else "LIVE",
                    fill.market_id,
                    fill.side.value,
                    fill.threshold,
                    fill.filled_quantity,
                    fill.average_price,
                    signal.model_prob,
                    signal.net_edge,
                    fill.fee_usd,
                )

                submitted_decisions.append(
                    SniperDecision(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        signal=signal,
                        risk_result=risk_res,
                        fill=fill,
                        reason=fill.reason,
                    )
                )

        self._decisions.extend(submitted_decisions)
        return immediate_decisions + rejected_decisions + submitted_decisions

    async def on_orderbook_snapshot(self, snapshot: OrderbookSnapshot) -> SniperDecision:
        """Hot-path handler for a single incoming L2 rung quote. Performs zero ML inference."""
        decisions = await self.on_orderbook_batch([snapshot])
        return decisions[0]

    async def trigger_kill_switch_and_cancel(self, reason: str, event_id: str | None = None) -> int:
        """Immediately halt all sniping and cancel open orders on the exchange adapter."""
        self.risk_manager.trigger_kill_switch(reason)
        logger.critical("KILL SWITCH TRIGGERED: %s", reason)
        return await self.adapter.cancel_all(event_id=event_id)

    async def run_event(
        self,
        event_id: str,
        timeout_seconds: float | None = None,
        keep_connected: bool = False,
        observation_watcher: Callable[[], Awaitable[LiveSensorReading | None]] | None = None,
        forecast_refresher: Callable[[LiveSensorReading], ForecastDistribution] | None = None,
        observation_poll_interval_seconds: float = 15.0,
    ) -> SniperRunSummary:
        """Subscribe to quotes for a pre-cached event and snipe mispriced rungs in parallel.

        If `observation_watcher` and `forecast_refresher` are provided, a background task
        polls for newer 5-minute ASOS / SPECI updates and atomically refreshes the cached
        forecast distribution whenever a fresher reading shifts temperature.
        """
        cached = self._forecast_cache.get(event_id)
        if cached is None:
            raise RuntimeError(
                f"Must call precache_forecast() for event '{event_id}' before run_event()"
            )

        self.config.validate_live_authorization(has_credentials=self.adapter.has_credentials)
        start_decisions_idx = len(self._decisions)
        start_fills_idx = len(self._fills)

        async def _handle_batch(batch: list[OrderbookSnapshot]) -> None:
            await self.on_orderbook_batch(batch)
            if self.risk_manager.kill_switch_triggered:
                ws_client.stop()

        ws_client = OrderbookWebSocketClient(
            adapter=self.adapter,
            event_id=event_id,
            rungs=list(cached.rungs),
            on_batch=_handle_batch,
        )

        if not keep_connected:
            await self.adapter.connect()
        await self.adapter.warm_connection()

        watcher_task: asyncio.Task[None] | None = None
        if observation_watcher is not None and forecast_refresher is not None:
            poll_interval = max(1.0, float(observation_poll_interval_seconds))

            async def _watch_observations() -> None:
                while not self.risk_manager.kill_switch_triggered:
                    try:
                        reading = await observation_watcher()
                        if reading is not None:
                            await self.refresh_if_newer_observation(
                                event_id=event_id,
                                new_reading=reading,
                                forecast_factory=forecast_refresher,
                            )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("Background observation watcher poll failed: %s", exc)
                    await asyncio.sleep(poll_interval)

            watcher_task = asyncio.create_task(_watch_observations())

        try:
            final_cdf = await ws_client.listen(timeout_seconds=timeout_seconds)
        finally:
            if watcher_task is not None:
                watcher_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher_task
            if not keep_connected:
                await self.adapter.disconnect()

        return SniperRunSummary(
            event_id=event_id,
            updates_processed=ws_client.updates_processed,
            decisions=self._decisions[start_decisions_idx:],
            fills=self._fills[start_fills_idx:],
            final_cdf=final_cdf,
            kill_switch_triggered=self.risk_manager.kill_switch_triggered,
        )

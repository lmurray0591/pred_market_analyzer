"""Live-guarded exchange executor, circuit breakers, and manual sportsbook alert formatter.

Safety invariants:
1. Strict `--dry-run` default (`dry_run=True`).
2. Triple-lock live opt-in: `dry_run=False` + exact `LIVE_TRADING_CONFIRMATION_PHRASE`
   (`I_UNDERSTAND_REAL_MONEY_AT_RISK`) + valid venue credentials.
3. Hard risk guardrails: max stake per trade, max exposure per event, daily max loss kill switch,
   and minimum book depth multiplier.
4. Polymarket US 5-second stopgap circuit breaker (5-minute cooldown on `PolymarketStopgapError`).
5. Sportsbook legs NEVER automate clicks or touch book APIs; they emit copy-pasteable alerts.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict

import httpx

from arbitrage.config import ArbConfig
from arbitrage.connectors.kalshi import KalshiArbConnector
from arbitrage.connectors.polymarket_us import PolymarketStopgapError, PolymarketUSConnector
from arbitrage.schemas import (
    ArbSignal,
    EntertainmentDislocationSignal,
    EvSignal,
    ExecutionReceipt,
    ExecutionRole,
    Venue,
)
from src.schemas import LIVE_TRADING_CONFIRMATION_PHRASE

logger = logging.getLogger(__name__)


def format_manual_arb_alert(signal: ArbSignal) -> str:
    """Format a copy-pasteable Book-First -> Exchange-Second manual sportsbook alert."""
    ev = signal.pair.event
    amer_str = (
        f"+{signal.book_american_odds}"
        if signal.book_american_odds > 0
        else str(signal.book_american_odds)
    )
    book_payout = signal.book_stake_usd * signal.book_decimal_odds
    exch_cost = signal.exchange_contracts * signal.exchange_limit_price
    pre_slip_profit = signal.guaranteed_payout_usd - (
        signal.book_stake_usd + exch_cost + signal.exchange_fee_usd
    )
    pre_slip_roi = pre_slip_profit / max(
        signal.book_stake_usd + exch_cost + signal.exchange_fee_usd, 0.01
    )
    delay_s = int(
        max(signal.pair.leg_a.source_delay_seconds, signal.pair.leg_b.source_delay_seconds)
    )
    warnings_str = (
        f" | Warnings: {', '.join(signal.pair.warning_codes)}" if signal.pair.warning_codes else ""
    )

    start_str = ev.start_time_utc.strftime("%Y-%m-%d %H:%M UTC")
    pre_slip_outlay = signal.total_outlay_usd - signal.slippage_haircut_usd
    lines = [
        "=" * 72,
        (
            f"[ARB ALERT +{signal.net_roi * 100:.2f}% NET] "
            f"{ev.league.value.upper()}: {ev.display_name} ({start_str})"
        ),
        (
            f"Settlement: {signal.pair.settlement_compat.value.upper()} | "
            f"Book Delay: {delay_s}s | Persist Target: 20s{warnings_str}"
        ),
        "-" * 72,
        "STEP 1 (BOOK FIRST - MANUAL):",
        f"  Venue:  {signal.book_venue.value.title()}",
        (
            f"  Bet:    {signal.book_outcome_name} ML @ {amer_str} "
            f"({signal.book_decimal_odds:.3f} decimal)"
        ),
        f"  Stake:  ${signal.book_stake_usd:.2f}  -->  Payout if wins: ${book_payout:.2f}",
        "STEP 2 (EXCHANGE HEDGE SECOND - ONLY AFTER STEP 1 CONFIRMED):",
        f"  Venue:  {signal.exchange_venue.value}  (Market: {signal.exchange_market_id})",
        (
            f"  Action: {signal.exchange_side}  {signal.exchange_contracts} contracts @ "
            f"${signal.exchange_limit_price:.4f}  "
            f"(Cost: ${exch_cost:.2f} + Fee: ${signal.exchange_fee_usd:.2f})"
        ),
        (
            f"  Total Outlay: ${pre_slip_outlay:.2f} + "
            f"${signal.slippage_haircut_usd:.2f} slippage buffer = "
            f"${signal.total_outlay_usd:.2f}"
        ),
        (
            f"  Guaranteed Payout: ${signal.guaranteed_payout_usd:.2f}  |  "
            f"Est. Net Profit: +${signal.net_profit_usd:.2f} "
            f"(+{pre_slip_roi * 100:.2f}% / +{signal.net_roi * 100:.2f}% post-slippage)"
        ),
        "=" * 72,
    ]
    return "\n".join(lines)


class ArbExecutor:
    """Guarded execution router with strict dry-run default and circuit breakers."""

    def __init__(
        self,
        *,
        config: ArbConfig | None = None,
        dry_run: bool = True,
        confirm_live_trading: str = "",
        kalshi: KalshiArbConnector | None = None,
        polymarket_us: PolymarketUSConnector | None = None,
        webhook_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or ArbConfig()
        self.dry_run = bool(dry_run)
        self.confirm_live_trading = confirm_live_trading
        self.kalshi = kalshi
        self.polymarket_us = polymarket_us
        self._webhook_client = webhook_client

        # Risk & circuit-breaker runtime state
        self.daily_realized_loss_usd: float = 0.0
        self.event_exposure_usd: dict[str, float] = defaultdict(float)
        self._pm_stopgap_until: float = 0.0

        # Triple-lock check immediately at construction if live requested
        if not self.dry_run and self.confirm_live_trading != LIVE_TRADING_CONFIRMATION_PHRASE:
            raise PermissionError(
                "Live trading blocked: exact confirmation phrase "
                f"'{LIVE_TRADING_CONFIRMATION_PHRASE}' is required."
            )

    @property
    def kill_switch_tripped(self) -> bool:
        return self.daily_realized_loss_usd >= self.config.daily_max_loss_usd

    @property
    def polymarket_circuit_open(self) -> bool:
        return time.monotonic() < self._pm_stopgap_until

    def record_realized_pnl(self, pnl_usd: float) -> None:
        """Update daily loss tracker (negative PnL increments daily loss toward kill switch)."""
        if pnl_usd < 0.0:
            self.daily_realized_loss_usd += abs(pnl_usd)

    def trip_polymarket_stopgap(self) -> None:
        self._pm_stopgap_until = time.monotonic() + self.config.polymarket_stopgap_cooldown_seconds
        logger.critical(
            "Polymarket US 5s stopgap circuit breaker tripped; cooling down for %.0fs",
            self.config.polymarket_stopgap_cooldown_seconds,
        )

    def _check_risk_guardrails(
        self,
        *,
        event_key: str,
        stake_usd: float,
        contracts: int,
        available_size: float,
    ) -> str | None:
        if self.kill_switch_tripped:
            return (
                f"Daily max loss kill switch tripped "
                f"(${self.daily_realized_loss_usd:.2f} >= ${self.config.daily_max_loss_usd:.2f})"
            )
        if stake_usd > self.config.max_stake_per_trade_usd + 1e-9:
            return (
                f"Stake ${stake_usd:.2f} exceeds max_stake_per_trade_usd "
                f"${self.config.max_stake_per_trade_usd:.2f}"
            )
        projected_event = self.event_exposure_usd[event_key] + stake_usd
        if projected_event > self.config.max_exposure_per_event_usd + 1e-9:
            return (
                f"Event exposure ${projected_event:.2f} exceeds max_exposure_per_event_usd "
                f"${self.config.max_exposure_per_event_usd:.2f}"
            )
        required_depth = contracts * self.config.min_book_depth_multiplier
        if available_size < required_depth - 1e-9:
            return (
                f"Insufficient book depth ({available_size:.1f} < {required_depth:.1f} "
                f"[{self.config.min_book_depth_multiplier}x order size])"
            )
        return None

    async def execute_ev_signal(self, signal: EvSignal) -> ExecutionReceipt:
        """Route a single-leg +EV signal (dry-run preview/simulation or guarded live order)."""
        venue = signal.quote.venue
        est_fee = round(signal.fee_per_contract * signal.recommended_contracts, 4)
        receipt_id = f"rcpt-{uuid.uuid4().hex[:12]}"

        if venue == Venue.POLYMARKET_US and self.polymarket_circuit_open:
            return ExecutionReceipt(
                receipt_id=receipt_id,
                signal_id=signal.signal_id,
                venue=venue,
                venue_market_id=signal.quote.venue_market_id,
                side=signal.target_side,
                execution_role=signal.execution_role,
                contracts=0,
                limit_price=signal.target_price,
                estimated_fee_usd=0.0,
                dry_run=self.dry_run,
                status="CIRCUIT_BREAKER_OPEN",
                message="Polymarket US 5s stopgap circuit breaker is open",
            )

        guardrail_err = self._check_risk_guardrails(
            event_key=signal.event.event_key,
            stake_usd=signal.recommended_stake_usd,
            contracts=signal.recommended_contracts,
            available_size=signal.available_size,
        )
        if guardrail_err is not None:
            return ExecutionReceipt(
                receipt_id=receipt_id,
                signal_id=signal.signal_id,
                venue=venue,
                venue_market_id=signal.quote.venue_market_id,
                side=signal.target_side,
                execution_role=signal.execution_role,
                contracts=0,
                limit_price=signal.target_price,
                estimated_fee_usd=0.0,
                dry_run=self.dry_run,
                status="REJECTED_GUARDRAIL",
                message=guardrail_err,
            )

        # Dry-run path: preview on Polymarket US if credentials exist, otherwise local simulation
        if self.dry_run:
            if (
                venue == Venue.POLYMARKET_US
                and self.polymarket_us is not None
                and self.polymarket_us.has_credentials
            ):
                try:
                    await self.polymarket_us.preview_order(
                        market_slug=signal.quote.venue_market_id,
                        side=signal.target_side,
                        contracts=signal.recommended_contracts,
                        limit_price=signal.target_price,
                    )
                    return ExecutionReceipt(
                        receipt_id=receipt_id,
                        signal_id=signal.signal_id,
                        venue=venue,
                        venue_market_id=signal.quote.venue_market_id,
                        side=signal.target_side,
                        execution_role=signal.execution_role,
                        contracts=signal.recommended_contracts,
                        limit_price=signal.target_price,
                        estimated_fee_usd=est_fee,
                        dry_run=True,
                        status="PREVIEW_OK",
                        message="Polymarket US /v1/orders/preview succeeded (dry-run)",
                    )
                except PolymarketStopgapError as exc:
                    self.trip_polymarket_stopgap()
                    return ExecutionReceipt(
                        receipt_id=receipt_id,
                        signal_id=signal.signal_id,
                        venue=venue,
                        venue_market_id=signal.quote.venue_market_id,
                        side=signal.target_side,
                        execution_role=signal.execution_role,
                        contracts=0,
                        limit_price=signal.target_price,
                        estimated_fee_usd=0.0,
                        dry_run=True,
                        status="CIRCUIT_BREAKER_OPEN",
                        message=str(exc),
                    )

            return ExecutionReceipt(
                receipt_id=receipt_id,
                signal_id=signal.signal_id,
                venue=venue,
                venue_market_id=signal.quote.venue_market_id,
                side=signal.target_side,
                execution_role=signal.execution_role,
                contracts=signal.recommended_contracts,
                limit_price=signal.target_price,
                estimated_fee_usd=est_fee,
                dry_run=True,
                status="DRY_RUN_SIMULATED",
                message="Dry-run simulated (no live order submitted)",
            )

        # Live path (triple-lock verified)
        client_order_id = f"arb-{uuid.uuid4().hex[:16]}"
        if venue == Venue.KALSHI:
            if self.kalshi is None or not self.kalshi.has_credentials:
                raise PermissionError(
                    "Kalshi connector with valid credentials is required for live orders"
                )
            tif = (
                "good_till_canceled"
                if signal.execution_role == ExecutionRole.MAKER
                else "immediate_or_cancel"
            )
            res = await self.kalshi.submit_limit_order(
                ticker=signal.quote.venue_market_id,
                side=signal.target_side,
                contracts=signal.recommended_contracts,
                limit_price=signal.target_price,
                client_order_id=client_order_id,
                time_in_force=tif,
            )
            order_id = str(res.get("order", res).get("order_id", client_order_id))
        elif venue == Venue.POLYMARKET_US:
            if self.polymarket_us is None or not self.polymarket_us.has_credentials:
                raise PermissionError(
                    "Polymarket US connector with valid credentials is required for live orders"
                )
            tif = (
                "TIME_IN_FORCE_GOOD_TILL_CANCEL"
                if signal.execution_role == ExecutionRole.MAKER
                else "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL"
            )
            try:
                res = await self.polymarket_us.submit_limit_order(
                    market_slug=signal.quote.venue_market_id,
                    side=signal.target_side,
                    contracts=signal.recommended_contracts,
                    limit_price=signal.target_price,
                    client_order_id=client_order_id,
                    tif=tif,
                )
            except PolymarketStopgapError as exc:
                self.trip_polymarket_stopgap()
                return ExecutionReceipt(
                    receipt_id=receipt_id,
                    signal_id=signal.signal_id,
                    venue=venue,
                    venue_market_id=signal.quote.venue_market_id,
                    side=signal.target_side,
                    execution_role=signal.execution_role,
                    contracts=0,
                    limit_price=signal.target_price,
                    estimated_fee_usd=0.0,
                    dry_run=False,
                    status="CIRCUIT_BREAKER_OPEN",
                    message=str(exc),
                )
            order_id = str(res.get("orderId", res.get("id", client_order_id)))
        else:
            raise ValueError(f"Unsupported live execution venue: {venue}")

        self.event_exposure_usd[signal.event.event_key] += signal.recommended_stake_usd
        return ExecutionReceipt(
            receipt_id=receipt_id,
            signal_id=signal.signal_id,
            venue=venue,
            venue_market_id=signal.quote.venue_market_id,
            side=signal.target_side,
            execution_role=signal.execution_role,
            contracts=signal.recommended_contracts,
            limit_price=signal.target_price,
            estimated_fee_usd=est_fee,
            dry_run=False,
            status="SUBMITTED",
            venue_order_id=order_id,
            message="Live order submitted",
        )

    async def emit_manual_arb_alert(self, signal: ArbSignal) -> tuple[str, ExecutionReceipt]:
        """Format & optionally webhook-push a manual Book-First -> Exchange-Second alert."""
        alert_text = format_manual_arb_alert(signal)
        if self.config.webhook_url:
            try:
                if self._webhook_client is not None:
                    await self._webhook_client.post(
                        self.config.webhook_url, json={"content": alert_text}
                    )
                else:
                    async with httpx.AsyncClient(timeout=8.0) as client:
                        await client.post(self.config.webhook_url, json={"content": alert_text})
            except Exception as exc:
                logger.warning("Webhook alert dispatch failed (non-fatal): %s", exc)

        receipt = ExecutionReceipt(
            receipt_id=f"rcpt-{uuid.uuid4().hex[:12]}",
            signal_id=signal.signal_id,
            venue=signal.exchange_venue,
            venue_market_id=signal.exchange_market_id,
            side=signal.exchange_side,
            execution_role=ExecutionRole.TAKER,
            contracts=signal.exchange_contracts,
            limit_price=signal.exchange_limit_price,
            estimated_fee_usd=signal.exchange_fee_usd,
            dry_run=True,
            status="MANUAL_ALERT_EMITTED",
            message="Manual sportsbook alert emitted; operator places Step 1 before Step 2",
        )
        return alert_text, receipt

    async def evaluate_entertainment_signal(
        self,
        signal: EntertainmentDislocationSignal,
        *,
        human_approved: bool = False,
    ) -> ExecutionReceipt:
        """Gate entertainment signals behind explicit human approval before any live routing."""
        receipt_id = f"rcpt-{uuid.uuid4().hex[:12]}"
        if signal.requires_human_approval and not human_approved and not self.dry_run:
            return ExecutionReceipt(
                receipt_id=receipt_id,
                signal_id=signal.signal_id,
                venue=signal.buy_yes_venue,
                venue_market_id=signal.pair.leg_a.venue_market_id,
                side="BUY_YES_AND_NO",
                execution_role=ExecutionRole.MAKER,
                contracts=0,
                limit_price=signal.buy_yes_price,
                estimated_fee_usd=0.0,
                dry_run=self.dry_run,
                status="REJECTED_GUARDRAIL",
                message=(
                    "Entertainment signal requires explicit human_approved=True "
                    "after rulebook check"
                ),
            )
        return ExecutionReceipt(
            receipt_id=receipt_id,
            signal_id=signal.signal_id,
            venue=signal.buy_yes_venue,
            venue_market_id=signal.pair.leg_a.venue_market_id,
            side="BUY_YES_AND_NO",
            execution_role=ExecutionRole.MAKER,
            contracts=signal.recommended_contracts,
            limit_price=signal.buy_yes_price,
            estimated_fee_usd=round(signal.estimated_fees * signal.recommended_contracts, 4),
            dry_run=True,
            status="DRY_RUN_SIMULATED",
            message=(
                f"Entertainment {signal.strategy.value} simulated "
                f"(APR={signal.annualized_roc_apr * 100:.1f}%)"
            ),
        )

"""Pre-trade risk guardrails: lot caps, notional caps, snipe windows, and daily max-loss kill switch."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict

from src.schemas import EdgeSignal, OrderFill, OrderSide, RiskLimits


class RiskCheckResult(BaseModel):
    """Outcome of a pre-trade risk check and position-sizing evaluation."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    approved_quantity: int = 0
    reason: str | None = None


class RiskManager:
    """Enforces strict per-trade/rung/event lot caps, snipe windows, and a daily kill switch."""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self._current_day: date | None = None
        self._daily_realized_pnl_usd: float = 0.0
        self._kill_switch_triggered: bool = False
        self._kill_switch_reason: str | None = None

        self._rung_lots: dict[tuple[str, str], int] = defaultdict(int)
        self._rung_fills: dict[tuple[str, str], int] = defaultdict(int)
        self._event_lots: dict[str, int] = defaultdict(int)
        self._event_notional_usd: dict[str, float] = defaultdict(float)
        self._bankroll_usd: float | None = self.limits.bankroll_usd

    def set_bankroll(self, bankroll_usd: float) -> None:
        """Update live account bankroll in USD for fractional-Kelly position sizing."""
        if bankroll_usd > 0.0:
            self._bankroll_usd = float(bankroll_usd)

    def _roll_day_if_needed(self, trade_date: date) -> None:
        if self._current_day is None:
            self._current_day = trade_date
            return
        if trade_date > self._current_day:
            self._current_day = trade_date
            self._daily_realized_pnl_usd = 0.0
            self._kill_switch_triggered = False
            self._kill_switch_reason = None

    @property
    def daily_realized_pnl_usd(self) -> float:
        return self._daily_realized_pnl_usd

    @property
    def kill_switch_triggered(self) -> bool:
        return self._kill_switch_triggered

    @property
    def kill_switch_reason(self) -> str | None:
        return self._kill_switch_reason

    def trigger_kill_switch(self, reason: str) -> None:
        """Manually or automatically halt all further order routing."""
        self._kill_switch_triggered = True
        self._kill_switch_reason = reason

    def reset_kill_switch(self) -> None:
        """Explicitly reset kill switch (e.g., manual operator intervention)."""
        self._kill_switch_triggered = False
        self._kill_switch_reason = None

    def record_realized_pnl(self, pnl_usd: float, trade_date: date | None = None) -> bool:
        """Record settled P&L and trip the daily max-loss kill switch if threshold is breached.

        Returns True if the kill switch is active after recording this P&L.
        """
        day = trade_date or datetime.now(UTC).date()
        self._roll_day_if_needed(day)
        self._daily_realized_pnl_usd += float(pnl_usd)

        if self._daily_realized_pnl_usd <= -self.limits.daily_max_loss_usd + 1e-9:
            self._kill_switch_triggered = True
            self._kill_switch_reason = (
                f"Daily max loss breached: {self._daily_realized_pnl_usd:.2f} USD "
                f"<= -{self.limits.daily_max_loss_usd:.2f} USD"
            )
        return self._kill_switch_triggered

    def check_and_size(
        self,
        signal: EdgeSignal,
        market_open_time: datetime | None = None,
        now: datetime | None = None,
    ) -> RiskCheckResult:
        """Validate all pre-trade risk constraints and compute capped contract quantity."""
        ts = now or signal.timestamp
        self._roll_day_if_needed(ts.date())

        if self._kill_switch_triggered:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=self._kill_switch_reason or "Kill switch active",
            )

        if signal.net_edge < self.limits.min_net_edge - 1e-12:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=(
                    f"Net edge {signal.net_edge:.4f} below minimum "
                    f"{self.limits.min_net_edge:.4f}"
                ),
            )

        quote_age = (ts - signal.timestamp).total_seconds()
        if quote_age > self.limits.max_quote_age_seconds:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=(
                    f"Stale orderbook quote ({quote_age:.2f}s > "
                    f"{self.limits.max_quote_age_seconds:.2f}s)"
                ),
            )

        if market_open_time is not None:
            since_open = (ts - market_open_time).total_seconds()
            if since_open < -1e-6:
                return RiskCheckResult(
                    approved=False,
                    approved_quantity=0,
                    reason=f"Quote received before market open ({since_open:.2f}s)",
                )
            if since_open > self.limits.snipe_window_seconds:
                return RiskCheckResult(
                    approved=False,
                    approved_quantity=0,
                    reason=(
                        f"Outside opening snipe window ({since_open:.1f}s > "
                        f"{self.limits.snipe_window_seconds:.1f}s)"
                    ),
                )

        rung_key = (signal.event_id, signal.market_id)
        if (
            self.limits.max_fills_per_rung > 0
            and self._rung_fills[rung_key] >= self.limits.max_fills_per_rung
        ):
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=f"Per-rung fill cap reached ({self.limits.max_fills_per_rung})",
            )
        remaining_rung = self.limits.max_lots_per_rung - self._rung_lots[rung_key]
        if remaining_rung <= 0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=f"Per-rung lot cap reached ({self.limits.max_lots_per_rung})",
            )

        remaining_event = self.limits.max_lots_per_event - self._event_lots[signal.event_id]
        if remaining_event <= 0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=f"Per-event lot cap reached ({self.limits.max_lots_per_event})",
            )

        unit_risk = signal.contract_cost_usd + signal.fee_per_contract
        remaining_notional = (
            self.limits.max_notional_per_event_usd - self._event_notional_usd[signal.event_id]
        )
        if remaining_notional <= 1e-9 or unit_risk <= 0.0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=(
                    "Per-event notional cap reached "
                    f"(${self.limits.max_notional_per_event_usd:.2f})"
                ),
            )
        max_by_notional = math.floor(remaining_notional / unit_risk)
        if max_by_notional <= 0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason="Insufficient remaining event notional for 1 contract",
            )

        qty = min(
            signal.available_size,
            self.limits.max_lots_per_trade,
            remaining_rung,
            remaining_event,
            max_by_notional,
        )
        if self.limits.kelly_fraction > 0.0 and self._bankroll_usd is not None and unit_risk < 1.0:
            kelly_full_frac = max(0.0, signal.net_edge) / max(1e-6, 1.0 - unit_risk)
            kelly_risk_usd = self._bankroll_usd * self.limits.kelly_fraction * kelly_full_frac
            kelly_lots = max(1, math.floor(kelly_risk_usd / unit_risk))
            qty = min(qty, kelly_lots)
        if qty <= 0:
            return RiskCheckResult(approved=False, approved_quantity=0, reason="Zero sized order")

        return RiskCheckResult(approved=True, approved_quantity=int(qty))

    def record_fill(self, fill: OrderFill) -> None:
        """Update live per-rung and per-event exposure ledgers after a fill or resting quote."""
        committed_qty = fill.filled_quantity + fill.resting_quantity
        if committed_qty <= 0:
            return
        rung_key = (fill.event_id, fill.market_id)
        self._rung_lots[rung_key] += committed_qty
        self._rung_fills[rung_key] += 1
        self._event_lots[fill.event_id] += committed_qty

        unit_cost = (
            fill.average_price if fill.side == OrderSide.BUY_YES else (1.0 - fill.average_price)
        )
        self._event_notional_usd[fill.event_id] += unit_cost * committed_qty + fill.fee_usd

    def rung_exposure_lots(self, event_id: str, market_id: str) -> int:
        return self._rung_lots[(event_id, market_id)]

    def event_exposure_lots(self, event_id: str) -> int:
        return self._event_lots[event_id]

    def event_exposure_notional_usd(self, event_id: str) -> float:
        return self._event_notional_usd[event_id]

    def seed_existing_positions(self, event_id: str, positions_by_market: dict[str, int]) -> None:
        """Seed pre-existing exchange positions so repeated runs do not stack above lot caps."""
        for market_id, qty in positions_by_market.items():
            if qty <= 0:
                continue
            self._rung_lots[(event_id, market_id)] += int(qty)
            self._rung_fills[(event_id, market_id)] += 1
            self._event_lots[event_id] += int(qty)

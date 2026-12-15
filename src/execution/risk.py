"""Pre-trade risk guardrails: lot caps, notional caps, snipe windows, and daily max-loss kill switch."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.models.base import bin_representatives
from src.schemas import (
    ContractType,
    EdgeSignal,
    ForecastDistribution,
    OrderFill,
    OrderRequest,
    OrderSide,
    OrderStatus,
    RiskLimits,
    contract_resolves_yes,
)


class RiskCheckResult(BaseModel):
    """Outcome of a pre-trade risk check and position-sizing evaluation."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    approved_quantity: int = 0
    reason: str | None = None


class RiskManager:
    """Enforces lot caps, notional caps, correlated PMF worst-case loss caps, and kill switch."""

    def __init__(
        self,
        limits: RiskLimits | None = None,
        state_path: str | Path | None = None,
    ) -> None:
        self.limits = limits or RiskLimits()
        self.state_path = Path(state_path) if state_path is not None else None
        self._current_day: date | None = None
        self._daily_realized_pnl_usd: float = 0.0
        self._kill_switch_triggered: bool = False
        self._kill_switch_reason: str | None = None

        self._rung_lots: dict[tuple[str, str], int] = defaultdict(int)
        self._event_lots: dict[str, int] = defaultdict(int)
        self._event_notional_usd: dict[str, float] = defaultdict(float)
        self._event_positions: dict[str, list[OrderFill]] = defaultdict(list)
        self._event_rungs: dict[str, set[str]] = defaultdict(set)

        self._pending_reservations: dict[str, OrderFill] = {}
        self._pending_rung_lots: dict[tuple[str, str], int] = defaultdict(int)
        self._pending_event_lots: dict[str, int] = defaultdict(int)
        self._pending_event_notional_usd: dict[str, float] = defaultdict(float)
        self._pending_event_rungs: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        if self.state_path is not None:
            self._load_state()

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

    @staticmethod
    def _unit_outcome_pnl(
        outcome_values: np.ndarray,
        side: OrderSide,
        contract_type: ContractType,
        threshold: float,
        upper_threshold: float | None,
        price: float,
        fee_per_contract: float,
    ) -> np.ndarray:
        """Compute per-contract net P&L across every discrete outcome bin value."""
        payouts = np.array(
            [
                1.0
                if contract_resolves_yes(
                    contract_type=contract_type,
                    threshold=threshold,
                    realized_value=float(y),
                    upper_threshold=upper_threshold,
                )
                else 0.0
                for y in outcome_values
            ],
            dtype=np.float64,
        )
        if side == OrderSide.BUY_YES:
            return payouts - price - fee_per_contract
        return price - payouts - fee_per_contract

    def event_outcome_pnl_profile(
        self,
        event_id: str,
        distribution: ForecastDistribution,
    ) -> np.ndarray:
        """Return net portfolio P&L vector across every PMF outcome bin for `event_id`."""
        outcome_values = distribution.reference_value + bin_representatives(
            np.asarray(distribution.deltas, dtype=np.float64)
        )
        total_pnl = np.zeros(len(outcome_values), dtype=np.float64)
        positions = list(self._event_positions.get(event_id, []))
        for pending in self._pending_reservations.values():
            if pending.event_id == event_id:
                positions.append(pending)
        for fill in positions:
            if fill.filled_quantity <= 0:
                continue
            fee_per_ct = fill.fee_usd / fill.filled_quantity
            unit_pnl = self._unit_outcome_pnl(
                outcome_values=outcome_values,
                side=fill.side,
                contract_type=fill.contract_type,
                threshold=fill.threshold,
                upper_threshold=fill.upper_threshold,
                price=fill.average_price,
                fee_per_contract=fee_per_ct,
            )
            total_pnl += unit_pnl * fill.filled_quantity
        return total_pnl

    def event_worst_case_loss_usd(
        self,
        event_id: str,
        distribution: ForecastDistribution,
    ) -> float:
        """Return correlated worst-case loss (USD >= 0) across all PMF outcome bins."""
        profile = self.event_outcome_pnl_profile(event_id, distribution)
        if len(profile) == 0:
            return 0.0
        return float(max(0.0, -float(np.min(profile))))

    def check_and_size(
        self,
        signal: EdgeSignal,
        market_open_time: datetime | None = None,
        now: datetime | None = None,
        distribution: ForecastDistribution | None = None,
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

        if self.limits.max_rungs_per_event is not None:
            distinct_rungs = self.event_distinct_rungs(signal.event_id)
            if (
                signal.market_id not in distinct_rungs
                and len(distinct_rungs) >= self.limits.max_rungs_per_event
            ):
                return RiskCheckResult(
                    approved=False,
                    approved_quantity=0,
                    reason=(
                        f"Per-event distinct rung cap reached ({self.limits.max_rungs_per_event})"
                    ),
                )

        rung_key = (signal.event_id, signal.market_id)
        remaining_rung = (
            self.limits.max_lots_per_rung
            - self._rung_lots[rung_key]
            - self._pending_rung_lots[rung_key]
        )
        if remaining_rung <= 0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=f"Per-rung lot cap reached ({self.limits.max_lots_per_rung})",
            )

        remaining_event = (
            self.limits.max_lots_per_event
            - self._event_lots[signal.event_id]
            - self._pending_event_lots[signal.event_id]
        )
        if remaining_event <= 0:
            return RiskCheckResult(
                approved=False,
                approved_quantity=0,
                reason=f"Per-event lot cap reached ({self.limits.max_lots_per_event})",
            )

        unit_risk = signal.contract_cost_usd + signal.fee_per_contract
        remaining_notional = (
            self.limits.max_notional_per_event_usd
            - self._event_notional_usd[signal.event_id]
            - self._pending_event_notional_usd[signal.event_id]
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

        # Enforce event-level correlated PMF worst-case loss cap when configured
        if (
            self.limits.max_event_worst_case_loss_usd is not None
            and distribution is not None
            and qty > 0
        ):
            cap = self.limits.max_event_worst_case_loss_usd
            outcome_values = distribution.reference_value + bin_representatives(
                np.asarray(distribution.deltas, dtype=np.float64)
            )
            base_pnl = self.event_outcome_pnl_profile(signal.event_id, distribution)
            unit_pnl = self._unit_outcome_pnl(
                outcome_values=outcome_values,
                side=signal.side,
                contract_type=signal.contract_type,
                threshold=signal.threshold,
                upper_threshold=signal.upper_threshold,
                price=signal.executable_price,
                fee_per_contract=signal.fee_per_contract,
            )
            max_by_pmf = qty
            for base_val, unit_val in zip(base_pnl, unit_pnl, strict=True):
                if unit_val < -1e-12:
                    headroom = base_val + cap
                    if headroom <= 1e-9:
                        max_by_pmf = 0
                        break
                    allowed = math.floor((headroom + 1e-12) / (-unit_val))
                    max_by_pmf = min(max_by_pmf, max(0, allowed))
            if max_by_pmf <= 0:
                return RiskCheckResult(
                    approved=False,
                    approved_quantity=0,
                    reason=(
                        "Event correlated PMF worst-case loss cap reached "
                        f"(${cap:.2f})"
                    ),
                )
            qty = min(qty, max_by_pmf)

        if qty <= 0:
            return RiskCheckResult(approved=False, approved_quantity=0, reason="Zero sized order")

        return RiskCheckResult(approved=True, approved_quantity=int(qty))

    def reserve_order(self, order: OrderRequest, fee_per_contract: float = 0.0) -> None:
        """Reserve lot, notional, and correlated PMF capacity while an order is in flight."""
        if order.quantity <= 0 or order.client_order_id in self._pending_reservations:
            return
        unit_cost = (
            order.limit_price if order.side == OrderSide.BUY_YES else (1.0 - order.limit_price)
        )
        fee_usd = max(0.0, float(fee_per_contract)) * order.quantity
        pending_fill = OrderFill(
            order_id=f"pending-{order.client_order_id}",
            client_order_id=order.client_order_id,
            event_id=order.event_id,
            market_id=order.market_id,
            threshold=order.threshold,
            contract_type=order.contract_type,
            upper_threshold=order.upper_threshold,
            side=order.side,
            status=OrderStatus.PENDING,
            filled_quantity=order.quantity,
            average_price=order.limit_price,
            fee_usd=fee_usd,
            is_dry_run=True,
        )
        self._pending_reservations[order.client_order_id] = pending_fill
        rung_key = (order.event_id, order.market_id)
        self._pending_rung_lots[rung_key] += order.quantity
        self._pending_event_lots[order.event_id] += order.quantity
        self._pending_event_notional_usd[order.event_id] += unit_cost * order.quantity + fee_usd
        self._pending_event_rungs[order.event_id][order.market_id] += 1

    def release_reservation(self, client_order_id: str) -> None:
        """Release a previously reserved in-flight order without recording a fill."""
        pending = self._pending_reservations.pop(client_order_id, None)
        if pending is None:
            return
        rung_key = (pending.event_id, pending.market_id)
        self._pending_rung_lots[rung_key] = max(
            0, self._pending_rung_lots[rung_key] - pending.filled_quantity
        )
        self._pending_event_lots[pending.event_id] = max(
            0, self._pending_event_lots[pending.event_id] - pending.filled_quantity
        )
        unit_cost = (
            pending.average_price
            if pending.side == OrderSide.BUY_YES
            else (1.0 - pending.average_price)
        )
        reserved_notional = unit_cost * pending.filled_quantity + pending.fee_usd
        self._pending_event_notional_usd[pending.event_id] = max(
            0.0, self._pending_event_notional_usd[pending.event_id] - reserved_notional
        )
        pending_rungs = self._pending_event_rungs.get(pending.event_id)
        if pending_rungs is not None and pending.market_id in pending_rungs:
            pending_rungs[pending.market_id] = max(0, pending_rungs[pending.market_id] - 1)
            if pending_rungs[pending.market_id] == 0:
                del pending_rungs[pending.market_id]

    def settle_reservation(self, client_order_id: str, fill: OrderFill) -> None:
        """Release an in-flight reservation and record the realized exchange fill."""
        self.release_reservation(client_order_id)
        self.record_fill(fill)

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        day_raw = raw.get("current_day")
        if isinstance(day_raw, str) and day_raw:
            self._current_day = date.fromisoformat(day_raw)
        self._daily_realized_pnl_usd = float(raw.get("daily_realized_pnl_usd", 0.0))
        self._kill_switch_triggered = bool(raw.get("kill_switch_triggered", False))
        self._kill_switch_reason = raw.get("kill_switch_reason")

        for fill_raw in raw.get("fills", []):
            fill = OrderFill.model_validate(fill_raw)
            if fill.filled_quantity <= 0:
                continue
            rung_key = (fill.event_id, fill.market_id)
            self._rung_lots[rung_key] += fill.filled_quantity
            self._event_lots[fill.event_id] += fill.filled_quantity
            unit_cost = (
                fill.average_price if fill.side == OrderSide.BUY_YES else (1.0 - fill.average_price)
            )
            self._event_notional_usd[fill.event_id] += (
                unit_cost * fill.filled_quantity + fill.fee_usd
            )
            self._event_positions[fill.event_id].append(fill)
            self._event_rungs[fill.event_id].add(fill.market_id)

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        all_fills = [
            fill.model_dump(mode="json")
            for fills in self._event_positions.values()
            for fill in fills
        ]
        # Keep only the most recent 500 fills to bound file size
        if len(all_fills) > 500:
            all_fills = all_fills[-500:]
        payload = {
            "current_day": self._current_day.isoformat() if self._current_day else None,
            "daily_realized_pnl_usd": self._daily_realized_pnl_usd,
            "kill_switch_triggered": self._kill_switch_triggered,
            "kill_switch_reason": self._kill_switch_reason,
            "fills": all_fills,
        }
        tmp_path = self.state_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(self.state_path)

    def record_fill(self, fill: OrderFill) -> None:
        """Update live per-rung, per-event, and correlated position ledgers after a fill."""
        if fill.filled_quantity <= 0:
            return
        rung_key = (fill.event_id, fill.market_id)
        self._rung_lots[rung_key] += fill.filled_quantity
        self._event_lots[fill.event_id] += fill.filled_quantity

        unit_cost = (
            fill.average_price if fill.side == OrderSide.BUY_YES else (1.0 - fill.average_price)
        )
        self._event_notional_usd[fill.event_id] += unit_cost * fill.filled_quantity + fill.fee_usd
        self._event_positions[fill.event_id].append(fill)
        self._event_rungs[fill.event_id].add(fill.market_id)
        self._save_state()

    def event_distinct_rungs(self, event_id: str) -> set[str]:
        """Return distinct market_ids currently filled or reserved for `event_id`."""
        rungs = set(self._event_rungs.get(event_id, set()))
        for market_id, count in self._pending_event_rungs.get(event_id, {}).items():
            if count > 0:
                rungs.add(market_id)
        return rungs

    def rung_exposure_lots(self, event_id: str, market_id: str) -> int:
        return self._rung_lots[(event_id, market_id)]

    def event_exposure_lots(self, event_id: str) -> int:
        return self._event_lots[event_id]

    def event_exposure_notional_usd(self, event_id: str) -> float:
        return self._event_notional_usd[event_id]

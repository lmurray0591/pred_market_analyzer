"""Executable bid/ask edge calculation and exchange taker fee models.

CRITICAL DESIGN RULE:
Net edge is ALWAYS computed against the executable market price:
  - Long YES  -> executable YES best ASK minus taker fee
  - Short YES -> executable YES best BID minus taker fee (equivalent to buying NO at 1 - best_bid)
Midpoint prices are NEVER used for trade triggering.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping

from src.schemas import (
    ContractType,
    EdgeSignal,
    ForecastDistribution,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderSide,
    RiskLimits,
)


class FeeModel(ABC):
    """Abstract exchange taker fee schedule."""

    @abstractmethod
    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        """Expected taker fee in USD per single $1-payout contract."""

    def total_fee_usd(
        self,
        executable_yes_price: float,
        quantity: int,
        side: OrderSide,
    ) -> float:
        """Total taker fee in USD for an order of `quantity` contracts."""
        if quantity <= 0:
            return 0.0
        return self.fee_per_contract(executable_yes_price, side) * quantity


class KalshiFeeModel(FeeModel):
    """Kalshi taker fee schedule: ceil(multiplier * n * p * (1 - p) * 100) / 100.

    With the standard taker multiplier of 0.07, the fee peaks at 1.75 cents per contract
    at p = 0.50 and tapers symmetrically toward 0 near the tails (0.01 / 0.99).
    """

    def __init__(self, taker_multiplier: float = 0.07, round_up_to_cent: bool = True) -> None:
        if taker_multiplier < 0.0:
            raise ValueError("taker_multiplier must be non-negative")
        self.taker_multiplier = float(taker_multiplier)
        self.round_up_to_cent = round_up_to_cent

    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        p = min(max(executable_yes_price, 0.0), 1.0)
        # p * (1 - p) is identical for YES (p) and NO (1 - p)
        return self.taker_multiplier * p * (1.0 - p)

    def total_fee_usd(
        self,
        executable_yes_price: float,
        quantity: int,
        side: OrderSide,
    ) -> float:
        if quantity <= 0:
            return 0.0
        p = min(max(executable_yes_price, 0.0), 1.0)
        raw_fee = self.taker_multiplier * quantity * p * (1.0 - p)
        if not self.round_up_to_cent:
            return raw_fee
        return math.ceil(raw_fee * 100.0 - 1e-12) / 100.0


class PolymarketFeeModel(FeeModel):
    """Polymarket CLOB taker fee schedule (configurable bps on outlay or min(p, 1-p))."""

    def __init__(self, taker_fee_bps: float = 0.0, use_symmetric_min_price: bool = False) -> None:
        if taker_fee_bps < 0.0:
            raise ValueError("taker_fee_bps must be non-negative")
        self.taker_fee_bps = float(taker_fee_bps)
        self.use_symmetric_min_price = use_symmetric_min_price

    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        p = min(max(executable_yes_price, 0.0), 1.0)
        rate = self.taker_fee_bps / 10_000.0
        if self.use_symmetric_min_price:
            return rate * min(p, 1.0 - p)
        cost = p if side == OrderSide.BUY_YES else (1.0 - p)
        return rate * cost


class FlatFeeModel(FeeModel):
    """Constant USD fee per contract (useful for fee-sensitivity studies and tests)."""

    def __init__(self, fee_usd_per_contract: float = 0.01) -> None:
        if fee_usd_per_contract < 0.0:
            raise ValueError("fee_usd_per_contract must be non-negative")
        self.fee_usd_per_contract = float(fee_usd_per_contract)

    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        return self.fee_usd_per_contract


class EdgeCalculator:
    """Evaluates net executable trading edge on threshold rungs strictly against bid/ask."""

    def __init__(
        self,
        fee_model: FeeModel | None = None,
        risk_limits: RiskLimits | None = None,
    ) -> None:
        self.fee_model = fee_model or KalshiFeeModel()
        self.risk_limits = risk_limits or RiskLimits()

    def _evaluate_side(
        self,
        snapshot: OrderbookSnapshot,
        model_prob: float,
        side: OrderSide,
        levels: list[OrderbookLevel],
        sweep_depth: bool,
    ) -> EdgeSignal | None:
        if not levels:
            return None

        active_levels = levels if sweep_depth else levels[:1]
        total_size = 0
        total_notional = 0.0
        total_fee = 0.0
        worst_price: float | None = None
        levels_swept = 0

        for lvl in active_levels:
            price = lvl.price
            if not (
                self.risk_limits.min_executable_price
                <= price
                <= self.risk_limits.max_executable_price
            ):
                break

            fee = self.fee_model.fee_per_contract(price, side)
            level_gross = (
                (model_prob - price) if side == OrderSide.BUY_YES else (price - model_prob)
            )
            level_net = level_gross - fee
            if level_net < self.risk_limits.min_net_edge - 1e-12:
                break

            total_size += lvl.size
            total_notional += price * lvl.size
            total_fee += fee * lvl.size
            worst_price = price
            levels_swept += 1

        if total_size <= 0 or worst_price is None:
            return None

        vwap_price = total_notional / total_size
        avg_fee = total_fee / total_size
        gross_edge = (
            (model_prob - vwap_price) if side == OrderSide.BUY_YES else (vwap_price - model_prob)
        )
        net_edge = gross_edge - avg_fee

        return EdgeSignal(
            event_id=snapshot.event_id,
            market_id=snapshot.market_id,
            threshold=snapshot.threshold,
            contract_type=snapshot.contract_type,
            upper_threshold=snapshot.upper_threshold,
            side=side,
            model_prob=model_prob,
            executable_price=vwap_price,
            limit_price=worst_price,
            levels_swept=levels_swept,
            fee_per_contract=avg_fee,
            gross_edge=gross_edge,
            net_edge=net_edge,
            available_size=total_size,
            timestamp=snapshot.timestamp,
        )

    def evaluate_rung(
        self,
        snapshot: OrderbookSnapshot,
        model_prob: float,
        sweep_depth: bool | None = None,
    ) -> EdgeSignal | None:
        """Compute net executable edge for a single rung; return EdgeSignal only if >= min_net_edge.

        - BUY_YES edge = model_prob - ask - fee(ask)
        - SELL_YES edge = bid - model_prob - fee(bid)
        When `sweep_depth` (or `risk_limits.sweep_l2_depth`) is True, walks deeper L2 levels
        whose marginal net edge still clears `min_net_edge`.
        """
        if not (0.0 <= model_prob <= 1.0):
            raise ValueError(f"model_prob must be in [0, 1], got {model_prob}")

        if snapshot.is_crossed:
            return None

        if self.risk_limits.require_two_sided_book and not snapshot.is_two_sided:
            return None

        spread = snapshot.spread
        if spread is not None and spread > self.risk_limits.max_spread + 1e-12:
            return None

        do_sweep = self.risk_limits.sweep_l2_depth if sweep_depth is None else sweep_depth
        candidates: list[EdgeSignal] = []

        long_sig = self._evaluate_side(
            snapshot=snapshot,
            model_prob=model_prob,
            side=OrderSide.BUY_YES,
            levels=snapshot.asks,
            sweep_depth=do_sweep,
        )
        if long_sig is not None:
            candidates.append(long_sig)

        short_sig = self._evaluate_side(
            snapshot=snapshot,
            model_prob=model_prob,
            side=OrderSide.SELL_YES,
            levels=snapshot.bids,
            sweep_depth=do_sweep,
        )
        if short_sig is not None:
            candidates.append(short_sig)

        if not candidates:
            return None
        return max(candidates, key=lambda sig: sig.net_edge)

    def evaluate_rung_contract(
        self,
        snapshot: OrderbookSnapshot,
        distribution: ForecastDistribution,
        sweep_depth: bool | None = None,
        integer_step: float = 1.0,
    ) -> EdgeSignal | None:
        """Evaluate a threshold or range-bracket snapshot against a ForecastDistribution."""
        exact_only = snapshot.contract_type == ContractType.AT_OR_ABOVE
        model_prob = distribution.prob_for_contract(
            contract_type=snapshot.contract_type,
            threshold=snapshot.threshold,
            upper_threshold=snapshot.upper_threshold,
            integer_step=integer_step,
            exact_grid_only=exact_only,
        )
        if model_prob is None:
            return None
        return self.evaluate_rung(snapshot, model_prob, sweep_depth=sweep_depth)

    def evaluate_event(
        self,
        snapshots: Mapping[str, OrderbookSnapshot],
        distribution: ForecastDistribution,
        sweep_depth: bool | None = None,
        integer_step: float = 1.0,
    ) -> list[EdgeSignal]:
        """Evaluate every rung/bracket snapshot in an event, sorted by net_edge desc."""
        signals: list[EdgeSignal] = []
        for snapshot in snapshots.values():
            signal = self.evaluate_rung_contract(
                snapshot=snapshot,
                distribution=distribution,
                sweep_depth=sweep_depth,
                integer_step=integer_step,
            )
            if signal is not None:
                signals.append(signal)
        signals.sort(key=lambda sig: sig.net_edge, reverse=True)
        return signals

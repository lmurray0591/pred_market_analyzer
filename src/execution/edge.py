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

from scipy.special import expit, logit

from src.schemas import (
    EdgeSignal,
    ForecastDistribution,
    OrderbookSnapshot,
    OrderSide,
    RiskLimits,
)


class FeeModel(ABC):
    """Abstract exchange taker and maker fee schedule."""

    @abstractmethod
    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        """Expected taker fee in USD per single $1-payout contract."""

    def maker_fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        """Expected passive maker fee in USD per single $1-payout contract (defaults to 0)."""
        return 0.0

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

    def total_maker_fee_usd(
        self,
        executable_yes_price: float,
        quantity: int,
        side: OrderSide,
    ) -> float:
        """Total maker fee in USD for a passive resting order of `quantity` contracts."""
        if quantity <= 0:
            return 0.0
        return self.maker_fee_per_contract(executable_yes_price, side) * quantity


class KalshiFeeModel(FeeModel):
    """Kalshi taker/maker fee schedule: ceil(multiplier * n * p * (1 - p) * 100) / 100.

    With the standard taker multiplier of 0.07, the taker fee peaks at 1.75 cents per contract
    at p = 0.50. Standard Kalshi maker fee multiplier defaults to 0.0175 (max ~0.44c at p = 0.50),
    or 0.0 on zero-maker-fee series.
    """

    def __init__(
        self,
        taker_multiplier: float = 0.07,
        maker_multiplier: float = 0.0175,
        round_up_to_cent: bool = True,
    ) -> None:
        if taker_multiplier < 0.0 or maker_multiplier < 0.0:
            raise ValueError("fee multipliers must be non-negative")
        self.taker_multiplier = float(taker_multiplier)
        self.maker_multiplier = float(maker_multiplier)
        self.round_up_to_cent = round_up_to_cent

    def fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        p = min(max(executable_yes_price, 0.0), 1.0)
        # p * (1 - p) is identical for YES (p) and NO (1 - p)
        return self.taker_multiplier * p * (1.0 - p)

    def maker_fee_per_contract(self, executable_yes_price: float, side: OrderSide) -> float:
        p = min(max(executable_yes_price, 0.0), 1.0)
        return self.maker_multiplier * p * (1.0 - p)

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

    def total_maker_fee_usd(
        self,
        executable_yes_price: float,
        quantity: int,
        side: OrderSide,
    ) -> float:
        if quantity <= 0 or self.maker_multiplier == 0.0:
            return 0.0
        p = min(max(executable_yes_price, 0.0), 1.0)
        raw_fee = self.maker_multiplier * quantity * p * (1.0 - p)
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

    def evaluate_rung(
        self,
        snapshot: OrderbookSnapshot,
        model_prob: float,
    ) -> EdgeSignal | None:
        """Compute net executable edge for a single rung; return EdgeSignal only if >= min_net_edge.

        - BUY_YES edge = model_prob - best_ask - fee(best_ask)
        - SELL_YES edge = best_bid - model_prob - fee(best_bid)
        """
        if not (0.0 <= model_prob <= 1.0):
            raise ValueError(f"model_prob must be in [0, 1], got {model_prob}")

        if snapshot.is_crossed:
            return None

        spread = snapshot.spread
        if spread is not None and spread > self.risk_limits.max_spread + 1e-12:
            return None

        eff_prob = min(max(model_prob, self.risk_limits.prob_floor), self.risk_limits.prob_ceil)
        if self.risk_limits.market_prior_weight > 0.0 and snapshot.midpoint is not None:
            w = self.risk_limits.market_prior_weight
            p_m = min(max(eff_prob, 1e-4), 1.0 - 1e-4)
            p_mkt = min(max(snapshot.midpoint, 0.01), 0.99)
            eff_prob = float(expit((1.0 - w) * float(logit(p_m)) + w * float(logit(p_mkt))))
            eff_prob = min(max(eff_prob, self.risk_limits.prob_floor), self.risk_limits.prob_ceil)
        model_prob = eff_prob

        candidates: list[EdgeSignal] = []

        # 1. Evaluate LONG YES against executable BEST ASK
        if (
            snapshot.best_ask is not None
            and snapshot.best_ask_size > 0
            and self.risk_limits.min_executable_price
            <= snapshot.best_ask
            <= self.risk_limits.max_executable_price
        ):
            ask = snapshot.best_ask
            fee = self.fee_model.fee_per_contract(ask, OrderSide.BUY_YES)
            gross_edge = model_prob - ask
            net_edge = gross_edge - fee
            if (
                self.risk_limits.min_net_edge - 1e-12
                <= net_edge
                <= self.risk_limits.max_net_edge + 1e-12
            ):
                candidates.append(
                    EdgeSignal(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        side=OrderSide.BUY_YES,
                        model_prob=model_prob,
                        executable_price=ask,
                        fee_per_contract=fee,
                        gross_edge=gross_edge,
                        net_edge=net_edge,
                        available_size=snapshot.best_ask_size,
                        timestamp=snapshot.timestamp,
                    )
                )

        # 2. Evaluate SHORT YES (BUY NO) against executable BEST BID
        if (
            snapshot.best_bid is not None
            and snapshot.best_bid_size > 0
            and self.risk_limits.min_executable_price
            <= snapshot.best_bid
            <= self.risk_limits.max_executable_price
        ):
            bid = snapshot.best_bid
            fee = self.fee_model.fee_per_contract(bid, OrderSide.SELL_YES)
            gross_edge = bid - model_prob
            net_edge = gross_edge - fee
            if (
                self.risk_limits.min_net_edge - 1e-12
                <= net_edge
                <= self.risk_limits.max_net_edge + 1e-12
            ):
                candidates.append(
                    EdgeSignal(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        side=OrderSide.SELL_YES,
                        model_prob=model_prob,
                        executable_price=bid,
                        fee_per_contract=fee,
                        gross_edge=gross_edge,
                        net_edge=net_edge,
                        available_size=snapshot.best_bid_size,
                        timestamp=snapshot.timestamp,
                    )
                )

        if not candidates:
            return None
        return max(candidates, key=lambda sig: sig.net_edge)

    def evaluate_maker_rung(
        self,
        snapshot: OrderbookSnapshot,
        model_prob: float,
    ) -> EdgeSignal | None:
        """Compute passive non-crossing maker quote (1c improvement) meeting min_net_edge."""
        if not (0.0 <= model_prob <= 1.0):
            raise ValueError(f"model_prob must be in [0, 1], got {model_prob}")

        if snapshot.is_crossed:
            return None

        spread = snapshot.spread
        maker_max_spread = max(self.risk_limits.max_spread, 0.45)
        if spread is not None and spread > maker_max_spread + 1e-12:
            return None

        eff_prob = min(max(model_prob, self.risk_limits.prob_floor), self.risk_limits.prob_ceil)
        if self.risk_limits.market_prior_weight > 0.0 and snapshot.midpoint is not None:
            w = self.risk_limits.market_prior_weight
            p_m = min(max(eff_prob, 1e-4), 1.0 - 1e-4)
            p_mkt = min(max(snapshot.midpoint, 0.01), 0.99)
            eff_prob = float(expit((1.0 - w) * float(logit(p_m)) + w * float(logit(p_mkt))))
            eff_prob = min(max(eff_prob, self.risk_limits.prob_floor), self.risk_limits.prob_ceil)

        min_c = max(1, math.ceil(self.risk_limits.min_executable_price * 100.0 - 1e-9))
        max_c = min(99, math.floor(self.risk_limits.max_executable_price * 100.0 + 1e-9))
        quote_size = max(1, self.risk_limits.max_lots_per_trade)
        candidates: list[EdgeSignal] = []

        # 1. Passive BUY_YES (resting YES bid strictly below best_ask)
        non_cross_max_c = (
            int(round(snapshot.best_ask * 100.0)) - 1 if snapshot.best_ask is not None else 99
        )
        bid_hi_c = min(max_c, non_cross_max_c)
        cand_bid_c: int | None = None
        if snapshot.best_bid is not None:
            curr_bid_c = int(round(snapshot.best_bid * 100.0))
            step_bid_c = min(curr_bid_c + 1, bid_hi_c)
            if step_bid_c >= max(min_c, curr_bid_c):
                cand_bid_c = step_bid_c
        else:
            for c in range(bid_hi_c, min_c - 1, -1):
                p_try = c / 100.0
                f_try = self.fee_model.maker_fee_per_contract(p_try, OrderSide.BUY_YES)
                if eff_prob - p_try - f_try >= self.risk_limits.min_net_edge - 1e-12:
                    cand_bid_c = c
                    break

        if cand_bid_c is not None and min_c <= cand_bid_c <= bid_hi_c:
            bid_price = round(cand_bid_c / 100.0, 2)
            fee = self.fee_model.maker_fee_per_contract(bid_price, OrderSide.BUY_YES)
            gross_edge = eff_prob - bid_price
            net_edge = gross_edge - fee
            if (
                self.risk_limits.min_net_edge - 1e-12
                <= net_edge
                <= self.risk_limits.max_net_edge + 1e-12
            ):
                candidates.append(
                    EdgeSignal(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        side=OrderSide.BUY_YES,
                        model_prob=eff_prob,
                        executable_price=bid_price,
                        fee_per_contract=fee,
                        gross_edge=gross_edge,
                        net_edge=net_edge,
                        available_size=quote_size,
                        is_maker=True,
                        timestamp=snapshot.timestamp,
                    )
                )

        # 2. Passive SELL_YES (resting YES ask strictly above best_bid)
        non_cross_min_c = (
            int(round(snapshot.best_bid * 100.0)) + 1 if snapshot.best_bid is not None else 1
        )
        ask_lo_c = max(min_c, non_cross_min_c)
        cand_ask_c: int | None = None
        if snapshot.best_ask is not None:
            curr_ask_c = int(round(snapshot.best_ask * 100.0))
            step_ask_c = max(curr_ask_c - 1, ask_lo_c)
            if step_ask_c <= min(max_c, curr_ask_c):
                cand_ask_c = step_ask_c
        else:
            for c in range(ask_lo_c, max_c + 1):
                p_try = c / 100.0
                f_try = self.fee_model.maker_fee_per_contract(p_try, OrderSide.SELL_YES)
                if p_try - eff_prob - f_try >= self.risk_limits.min_net_edge - 1e-12:
                    cand_ask_c = c
                    break

        if cand_ask_c is not None and ask_lo_c <= cand_ask_c <= max_c:
            ask_price = round(cand_ask_c / 100.0, 2)
            fee = self.fee_model.maker_fee_per_contract(ask_price, OrderSide.SELL_YES)
            gross_edge = ask_price - eff_prob
            net_edge = gross_edge - fee
            if (
                self.risk_limits.min_net_edge - 1e-12
                <= net_edge
                <= self.risk_limits.max_net_edge + 1e-12
            ):
                candidates.append(
                    EdgeSignal(
                        event_id=snapshot.event_id,
                        market_id=snapshot.market_id,
                        threshold=snapshot.threshold,
                        side=OrderSide.SELL_YES,
                        model_prob=eff_prob,
                        executable_price=ask_price,
                        fee_per_contract=fee,
                        gross_edge=gross_edge,
                        net_edge=net_edge,
                        available_size=quote_size,
                        is_maker=True,
                        timestamp=snapshot.timestamp,
                    )
                )

        if not candidates:
            return None
        return max(candidates, key=lambda sig: sig.net_edge)

    def evaluate_event(
        self,
        snapshots: Mapping[str, OrderbookSnapshot],
        distribution: ForecastDistribution,
    ) -> list[EdgeSignal]:
        """Evaluate every rung snapshot in an event and return signals sorted by net_edge desc."""
        signals: list[EdgeSignal] = []
        for snapshot in snapshots.values():
            model_prob = distribution.prob_at_or_above(snapshot.threshold)
            if model_prob is None:
                continue
            signal = self.evaluate_rung(snapshot, model_prob)
            if signal is not None:
                signals.append(signal)
        signals.sort(key=lambda sig: sig.net_edge, reverse=True)
        return signals

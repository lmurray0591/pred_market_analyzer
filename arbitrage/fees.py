"""Post-Dec 31, 2026 exchange fee schedules, odds conversions, and sharp-book devigging.

Fee precision & steady-state formulas:
- Kalshi Direct Member: $0.0001 rounding (ceil to 4 decimal places).
  - Taker: M * 0.07 * C * p * (1 - p)
  - Maker: $0.00 on standard series; M * 0.0175 * C * p * (1 - p) on designated maker-fee series.
- Polymarket US (Post-Dec 31, 2026 baseline, ignoring expiring 70% promo):
  - API Taker: 0.0695 * C * p * (1 - p)
  - Maker (Tier 1 straight markets): $0.00
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.optimize import brentq

from arbitrage.schemas import ExecutionRole, Venue

# Series with Kalshi designated maker fees (0.0175 * M * C * p * (1 - p)).
# Overridable/inspectable via live GET /series metadata when available.
DESIGNATED_MAKER_FEE_SERIES: frozenset[str] = frozenset(
    {
        "KXNFLGAME",
        "KXNBAGAME_PROP",
        "KXNCAAFGAME",
        "KXNFLSPREAD",
        "KXNFLTOTAL",
    }
)

KALSHI_TAKER_COEFF = 0.07
KALSHI_DESIGNATED_MAKER_COEFF = 0.0175
POLYMARKET_US_API_TAKER_COEFF = 0.0695


def _round_up_precision(raw_fee: float, direct_member: bool = True) -> float:
    if raw_fee <= 0.0:
        return 0.0
    scale = 10_000.0 if direct_member else 100.0
    return math.ceil(round(raw_fee * scale, 9)) / scale


def is_kalshi_maker_fee_series(series_ticker: str | None) -> bool:
    """Return True if `series_ticker` is in Kalshi's designated maker-fee series list."""
    if not series_ticker:
        return False
    return series_ticker.strip().upper() in DESIGNATED_MAKER_FEE_SERIES


def kalshi_taker_fee(
    contracts: float,
    price: float,
    *,
    fee_multiplier: float = 1.0,
    direct_member: bool = True,
) -> float:
    """Exact Kalshi taker fee in USD for `contracts` at executable price `price`."""
    if contracts <= 0.0:
        return 0.0
    p = min(max(float(price), 0.0), 1.0)
    raw = float(fee_multiplier) * KALSHI_TAKER_COEFF * float(contracts) * p * (1.0 - p)
    return _round_up_precision(raw, direct_member=direct_member)


def kalshi_maker_fee(
    contracts: float,
    price: float,
    *,
    series_ticker: str | None = None,
    fee_multiplier: float = 1.0,
    is_maker_fee_series: bool | None = None,
    direct_member: bool = True,
) -> float:
    """Exact Kalshi maker fee in USD ($0.00 standard; 0.0175*M*C*p*(1-p) on designated series)."""
    if contracts <= 0.0:
        return 0.0
    has_maker_fee = (
        is_maker_fee_series
        if is_maker_fee_series is not None
        else is_kalshi_maker_fee_series(series_ticker)
    )
    if not has_maker_fee:
        return 0.0
    p = min(max(float(price), 0.0), 1.0)
    raw = float(fee_multiplier) * KALSHI_DESIGNATED_MAKER_COEFF * float(contracts) * p * (1.0 - p)
    return _round_up_precision(raw, direct_member=direct_member)


def polymarket_us_taker_fee(
    contracts: float,
    price: float,
    *,
    rate: float = POLYMARKET_US_API_TAKER_COEFF,
) -> float:
    """Polymarket US post-Dec 31 API taker fee: 0.0695 * C * p * (1 - p)."""
    if contracts <= 0.0:
        return 0.0
    p = min(max(float(price), 0.0), 1.0)
    raw = float(rate) * float(contracts) * p * (1.0 - p)
    return round(raw, 8)


def polymarket_us_maker_fee(contracts: float, price: float) -> float:
    """Polymarket US Tier 1 straight-market maker fee ($0.00)."""
    _ = (contracts, price)
    return 0.0


def venue_fee_usd(
    venue: Venue,
    role: ExecutionRole,
    contracts: float,
    price: float,
    *,
    series_ticker: str | None = None,
    fee_multiplier: float = 1.0,
    is_maker_fee_series: bool | None = None,
    direct_member: bool = True,
    polymarket_taker_rate: float = POLYMARKET_US_API_TAKER_COEFF,
) -> float:
    """Unified total fee calculator across Kalshi, Polymarket US, and sportsbooks ($0 explicit)."""
    if contracts <= 0.0:
        return 0.0
    if venue == Venue.KALSHI:
        if role == ExecutionRole.MAKER:
            return kalshi_maker_fee(
                contracts,
                price,
                series_ticker=series_ticker,
                fee_multiplier=fee_multiplier,
                is_maker_fee_series=is_maker_fee_series,
                direct_member=direct_member,
            )
        return kalshi_taker_fee(
            contracts,
            price,
            fee_multiplier=fee_multiplier,
            direct_member=direct_member,
        )
    if venue == Venue.POLYMARKET_US:
        if role == ExecutionRole.MAKER:
            return polymarket_us_maker_fee(contracts, price)
        return polymarket_us_taker_fee(contracts, price, rate=polymarket_taker_rate)
    # Sportsbooks embed vig inside quoted odds (zero explicit commission)
    return 0.0


def venue_fee_per_contract(
    venue: Venue,
    role: ExecutionRole,
    price: float,
    *,
    series_ticker: str | None = None,
    fee_multiplier: float = 1.0,
    is_maker_fee_series: bool | None = None,
    direct_member: bool = True,
    polymarket_taker_rate: float = POLYMARKET_US_API_TAKER_COEFF,
) -> float:
    """Fee per single $1-payout contract."""
    return venue_fee_usd(
        venue=venue,
        role=role,
        contracts=1.0,
        price=price,
        series_ticker=series_ticker,
        fee_multiplier=fee_multiplier,
        is_maker_fee_series=is_maker_fee_series,
        direct_member=direct_member,
        polymarket_taker_rate=polymarket_taker_rate,
    )


def american_to_decimal(american_odds: int) -> float:
    """Convert American moneyline odds (e.g. -110, +145) to decimal odds (> 1.0)."""
    if american_odds == 0 or -100 < american_odds < 100:
        raise ValueError(f"Invalid American odds: {american_odds}")
    if american_odds > 0:
        return 1.0 + (american_odds / 100.0)
    return 1.0 + (100.0 / abs(american_odds))


def decimal_to_american(decimal_odds: float) -> int:
    """Convert decimal odds (> 1.0) to nearest integer American odds."""
    if decimal_odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {decimal_odds}")
    if decimal_odds >= 2.0:
        return int(round((decimal_odds - 1.0) * 100.0))
    return int(round(-100.0 / (decimal_odds - 1.0)))


def decimal_to_implied_prob(decimal_odds: float) -> float:
    """Raw implied probability (with vig) from decimal odds."""
    if decimal_odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {decimal_odds}")
    return 1.0 / decimal_odds


def multiplicative_devig(implied_probs: Sequence[float]) -> tuple[float, ...]:
    """Normalize raw implied probabilities proportionally so they sum to 1.0."""
    if len(implied_probs) < 2:
        raise ValueError("Devigging requires at least 2 outcome probabilities")
    if any(p <= 0.0 or p >= 1.0 for p in implied_probs):
        raise ValueError(f"All implied probabilities must lie in (0, 1): {implied_probs}")
    total = sum(implied_probs)
    return tuple(p / total for p in implied_probs)


def power_devig(implied_probs: Sequence[float]) -> tuple[float, ...]:
    """Power-method devigging: solve sum(q_i^k) = 1 via scipy.optimize.brentq.

    Outperforms multiplicative devigging on heavy favorites/underdogs by modeling
    favorite-longshot bias. Falls back cleanly to multiplicative when overround <= 1.0.
    """
    if len(implied_probs) < 2:
        raise ValueError("Devigging requires at least 2 outcome probabilities")
    if any(p <= 0.0 or p >= 1.0 for p in implied_probs):
        raise ValueError(f"All implied probabilities must lie in (0, 1): {implied_probs}")

    overround = sum(implied_probs)
    if abs(overround - 1.0) < 1e-12:
        return tuple(float(p) for p in implied_probs)
    if overround < 1.0:
        # Rare negative-overround line: solve on (0.05, 1.0]
        lo, hi = 0.05, 1.0
    else:
        lo, hi = 1.0, 20.0

    def objective(k: float) -> float:
        return sum(p**k for p in implied_probs) - 1.0

    try:
        k_star = float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))
    except ValueError:
        return multiplicative_devig(implied_probs)

    fair = tuple(p**k_star for p in implied_probs)
    total = sum(fair)
    return tuple(p / total for p in fair)


def blend_sharp_consensus(
    book_fair_and_overround: Sequence[tuple[float, float]],
) -> float:
    """Inverse-overround weighted consensus across sharp books (Pinnacle, Circa).

    Weight for book j: w_j = 1 / max(overround_j - 1.0, 0.005).
    """
    if not book_fair_and_overround:
        raise ValueError("At least one sharp book quote is required for consensus blending")
    weighted_sum = 0.0
    weight_total = 0.0
    for fair_prob, overround in book_fair_and_overround:
        w = 1.0 / max(overround - 1.0, 0.005)
        weighted_sum += w * fair_prob
        weight_total += w
    return weighted_sum / weight_total

"""Canonical Pydantic v2 schemas for cross-platform arbitrage & sharp-consensus +EV.

CRITICAL DESIGN RULE:
Every trading decision uses executable `yes_bid` / `yes_ask` with available size (never midpoints).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Venue(StrEnum):
    KALSHI = "kalshi"
    POLYMARKET_US = "polymarket_us"
    PINNACLE = "pinnacle"
    CIRCA = "circa"
    DRAFTKINGS = "draftkings"
    FANDUEL = "fanduel"
    BETMGM = "betmgm"


EXCHANGE_VENUES: frozenset[Venue] = frozenset({Venue.KALSHI, Venue.POLYMARKET_US})
SHARP_BOOK_VENUES: frozenset[Venue] = frozenset({Venue.PINNACLE, Venue.CIRCA})
SOFT_BOOK_VENUES: frozenset[Venue] = frozenset({Venue.DRAFTKINGS, Venue.FANDUEL, Venue.BETMGM})


class MarketCategory(StrEnum):
    SPORTS_ML = "sports_ml"
    SPORTS_FUTURES = "sports_futures"
    ENTERTAINMENT = "entertainment"


class League(StrEnum):
    NFL = "nfl"
    NBA = "nba"
    MLB = "mlb"
    NHL = "nhl"
    OSCARS = "oscars"
    GRAMMYS = "grammys"
    BOX_OFFICE = "box_office"
    OTHER = "other"


class SettlementRuleCompat(StrEnum):
    VERIFIED_COMPATIBLE = "verified_compatible"
    TIE_DIVERGENCE_WARNING = "tie_divergence_warning"
    RAINOUT_LFMP_WARNING = "rainout_lfmp_warning"
    SOURCE_CUTOFF_WARNING = "source_cutoff_warning"
    BLOCKED = "blocked"


class ExecutionRole(StrEnum):
    MAKER = "maker"
    TAKER = "taker"


class SignalStrategy(StrEnum):
    SHARP_EV = "sharp_ev"
    BOOK_EXCHANGE_ARB = "book_exchange_arb"
    ENTERTAINMENT_APR_ARB = "entertainment_apr_arb"
    ENTERTAINMENT_CONVERGENCE = "entertainment_convergence"


class AuthStatus(BaseModel):
    """Result of a non-destructive venue authentication & connectivity check."""

    model_config = ConfigDict(frozen=True)

    venue: str
    configured: bool
    authenticated: bool
    ok: bool
    balance_usd: float | None = None
    credits_remaining: int | None = None
    preview_ok: bool | None = None
    message: str = ""
    checked_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CanonicalEvent(BaseModel):
    """Canonical cross-venue event and outcome identity."""

    model_config = ConfigDict(frozen=True)

    event_key: str = Field(min_length=3)
    category: MarketCategory
    league: League
    start_time_utc: datetime
    settlement_time_utc: datetime
    home_entity_id: str | None = None
    away_entity_id: str | None = None
    outcome_entity_id: str = Field(min_length=1)
    display_name: str
    is_regular_season: bool = True


class BookLevel(BaseModel):
    """Single executable orderbook price level."""

    model_config = ConfigDict(frozen=True)

    price: float = Field(ge=0.0001, le=0.9999)
    size: float = Field(gt=0.0)


class VenueQuote(BaseModel):
    """Executable bid/ask quote for a single outcome on a specific venue."""

    model_config = ConfigDict(frozen=True)

    venue: Venue
    event_key: str = Field(min_length=3)
    outcome_entity_id: str = Field(min_length=1)
    venue_market_id: str = Field(min_length=1)
    venue_side_label: str = Field(min_length=1)
    yes_bid: float | None = Field(default=None, ge=0.0001, le=0.9999)
    yes_ask: float | None = Field(default=None, ge=0.0001, le=0.9999)
    yes_bid_size: float = Field(default=0.0, ge=0.0)
    yes_ask_size: float = Field(default=0.0, ge=0.0)
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()
    american_odds: int | None = None
    decimal_odds: float | None = Field(default=None, gt=1.0)
    series_ticker: str | None = None
    fee_multiplier: float = Field(default=1.0, ge=0.0)
    is_maker_fee_series: bool = False
    min_tick_size: float = Field(default=0.01, gt=0.0, le=0.1)
    fetched_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_delay_seconds: float = Field(default=0.0, ge=0.0)
    # Optional metadata used by matcher & settlement validator
    category: MarketCategory = MarketCategory.SPORTS_ML
    league: League = League.OTHER
    home_entity_id: str | None = None
    away_entity_id: str | None = None
    display_name: str = ""
    start_time_utc: datetime | None = None
    settlement_time_utc: datetime | None = None
    is_regular_season: bool = True
    is_three_way: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_non_crossed_book(self) -> VenueQuote:
        if (
            self.yes_bid is not None
            and self.yes_ask is not None
            and self.yes_bid >= self.yes_ask - 1e-12
        ):
            raise ValueError(
                f"Crossed orderbook rejected for {self.venue_market_id}: "
                f"yes_bid={self.yes_bid} >= yes_ask={self.yes_ask}"
            )
        return self

    @property
    def no_ask(self) -> float | None:
        """Executable cost to BUY NO (= 1 - best YES bid)."""
        if self.yes_bid is None:
            return None
        return round(1.0 - self.yes_bid, 4)

    @property
    def no_ask_size(self) -> float:
        return self.yes_bid_size

    @property
    def no_bid(self) -> float | None:
        """Executable proceeds to SELL NO (= 1 - best YES ask)."""
        if self.yes_ask is None:
            return None
        return round(1.0 - self.yes_ask, 4)

    @property
    def spread(self) -> float | None:
        if self.yes_bid is None or self.yes_ask is None:
            return None
        return round(self.yes_ask - self.yes_bid, 4)


class MatchedMarketPair(BaseModel):
    """Cross-venue matched market pair with explicit orientation and settlement-rule proof."""

    model_config = ConfigDict(frozen=True)

    pair_id: str = Field(min_length=3)
    event: CanonicalEvent
    leg_a: VenueQuote
    leg_b: VenueQuote
    leg_a_buys_outcome_yes: bool
    leg_b_buys_outcome_yes: bool
    settlement_compat: SettlementRuleCompat
    warning_codes: tuple[str, ...] = ()
    matched_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    side_orientation_verified: bool

    @model_validator(mode="after")
    def _validate_orientation_invariant(self) -> MatchedMarketPair:
        if (
            self.settlement_compat != SettlementRuleCompat.BLOCKED
            and not self.side_orientation_verified
        ):
            raise ValueError(
                "MatchedMarketPair invariant violated: side_orientation_verified must be True "
                "whenever settlement_compat != BLOCKED"
            )
        return self


class EvSignal(BaseModel):
    """Engine 1: Single-leg +EV signal against devigged Pinnacle/Circa sharp consensus."""

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(min_length=3)
    event: CanonicalEvent
    quote: VenueQuote
    target_side: Literal["BUY_YES", "BUY_NO"]
    execution_role: ExecutionRole
    target_price: float = Field(gt=0.0, lt=1.0)
    sharp_fair_prob: float = Field(gt=0.0, lt=1.0)
    sharp_sources: tuple[Venue, ...]
    devig_method: Literal["power", "multiplicative"]
    gross_edge: float
    fee_per_contract: float = Field(ge=0.0)
    net_edge: float
    kelly_fraction: float = Field(gt=0.0, le=1.0)
    recommended_contracts: int = Field(ge=1)
    recommended_stake_usd: float = Field(gt=0.0)
    available_size: float = Field(gt=0.0)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ArbSignal(BaseModel):
    """Engine 2: Manual Soft Sportsbook (Book First) -> Exchange Hedge (Second) arb signal."""

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(min_length=3)
    pair: MatchedMarketPair
    book_venue: Venue
    book_outcome_name: str
    book_american_odds: int
    book_decimal_odds: float = Field(gt=1.0)
    book_stake_usd: float = Field(gt=0.0)
    exchange_venue: Venue
    exchange_market_id: str
    exchange_side: Literal["BUY_YES", "BUY_NO"]
    exchange_limit_price: float = Field(gt=0.0, lt=1.0)
    exchange_contracts: int = Field(ge=1)
    exchange_fee_usd: float = Field(ge=0.0)
    slippage_haircut_usd: float = Field(ge=0.0)
    total_outlay_usd: float = Field(gt=0.0)
    guaranteed_payout_usd: float = Field(gt=0.0)
    net_profit_usd: float
    net_roi: float
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EntertainmentDislocationSignal(BaseModel):
    """Engine 3: APR-gated Kalshi <-> Polymarket US Entertainment/Culture dislocation."""

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(min_length=3)
    pair: MatchedMarketPair
    strategy: Literal[
        SignalStrategy.ENTERTAINMENT_APR_ARB,
        SignalStrategy.ENTERTAINMENT_CONVERGENCE,
    ]
    buy_yes_venue: Venue
    buy_yes_price: float = Field(gt=0.0, lt=1.0)
    buy_no_venue: Venue
    buy_no_price: float = Field(gt=0.0, lt=1.0)
    gross_dislocation: float
    estimated_fees: float = Field(ge=0.0)
    net_return: float
    lockup_days: float = Field(ge=1.0)
    annualized_roc_apr: float
    requires_human_approval: bool = True
    recommended_contracts: int = Field(ge=1)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PaperTrade(BaseModel):
    """Simulated trade record stored in SQLite WAL ledger and JSONL audit trail."""

    model_config = ConfigDict(frozen=True)

    trade_id: str = Field(min_length=3)
    signal_id: str = Field(min_length=3)
    strategy: SignalStrategy
    event_key: str
    venue: Venue
    venue_market_id: str
    side: str
    execution_role: ExecutionRole
    entry_price: float = Field(gt=0.0, lt=1.0)
    contracts: float = Field(gt=0.0)
    stake_usd: float = Field(gt=0.0)
    fee_usd: float = Field(ge=0.0)
    slippage_usd: float = Field(default=0.0, ge=0.0)
    expected_net_edge: float
    persisted_5s: bool | None = None
    persisted_20s: bool | None = None
    price_at_5s: float | None = None
    price_at_20s: float | None = None
    status: Literal["OPEN", "SETTLED", "EXPIRED_UNFILLED"] = "OPEN"
    realized_pnl_usd: float | None = None
    opened_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    settled_at_utc: datetime | None = None


class ClvSnapshot(BaseModel):
    """Closing Line Value (CLV) capture against sharp consensus prior to game start."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str = Field(min_length=3)
    signal_id: str = Field(min_length=3)
    event_key: str
    outcome_entity_id: str
    signal_entry_prob: float = Field(gt=0.0, lt=1.0)
    closing_fair_prob: float = Field(gt=0.0, lt=1.0)
    closing_sources: tuple[Venue, ...]
    clv_delta: float
    captured_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    minutes_before_start: float


class Gate1Metrics(BaseModel):
    """Gate 1 quantitative validation summary evaluated from the paper ledger."""

    model_config = ConfigDict(frozen=True)

    window_start_utc: datetime
    window_end_utc: datetime
    total_qualified_signals: int = Field(ge=0)
    signals_per_week: float = Field(ge=0.0)
    ev_sample_size: int = Field(ge=0)
    ev_mean_clv: float | None = None
    ev_clv_pvalue: float | None = None
    arb_sample_size: int = Field(ge=0)
    arb_mean_net_roi: float | None = None
    persistence_5s_rate: float | None = None
    persistence_20s_rate: float | None = None
    side_inversion_errors: int = Field(default=0, ge=0)
    unflagged_settlement_errors: int = Field(default=0, ge=0)
    gate1_status: Literal["PASS", "FAIL", "INSUFFICIENT_DATA"]
    failed_criteria: tuple[str, ...] = ()


class ExecutionReceipt(BaseModel):
    """Outcome of an order preview, dry-run simulation, or guarded live execution."""

    model_config = ConfigDict(frozen=True)

    receipt_id: str = Field(min_length=3)
    signal_id: str
    venue: Venue
    venue_market_id: str
    side: str
    execution_role: ExecutionRole
    contracts: int = Field(ge=0)
    limit_price: float = Field(gt=0.0, lt=1.0)
    estimated_fee_usd: float = Field(ge=0.0)
    dry_run: bool
    status: Literal[
        "DRY_RUN_SIMULATED",
        "PREVIEW_OK",
        "SUBMITTED",
        "REJECTED_GUARDRAIL",
        "CIRCUIT_BREAKER_OPEN",
        "MANUAL_ALERT_EMITTED",
    ]
    venue_order_id: str | None = None
    message: str = ""
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))

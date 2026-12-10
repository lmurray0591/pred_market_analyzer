"""Strict Pydantic v2 schemas for market rungs, orderbooks, forecasts, orders, and risk limits."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LIVE_TRADING_CONFIRMATION_PHRASE = "I_UNDERSTAND_REAL_MONEY_AT_RISK"


class ExchangeName(StrEnum):
    """Supported prediction market venues."""

    KALSHI = "kalshi"
    POLYMARKET = "polymarket"
    PAPER = "paper"


class TradingMode(StrEnum):
    """Execution mode. Always defaults to DRY_RUN."""

    DRY_RUN = "dry_run"
    LIVE = "live"


class OrderSide(StrEnum):
    """Trade direction expressed in terms of the YES rung contract.

    - BUY_YES: Long the threshold rung P(Y >= T) at the executable YES best ask.
    - SELL_YES: Short the threshold rung (economically equivalent to buying NO at 1 - best_bid)
      against the executable YES best bid.
    """

    BUY_YES = "buy_yes"
    SELL_YES = "sell_yes"


class OrderType(StrEnum):
    """Supported order execution types."""

    IOC = "ioc"
    LIMIT = "limit"
    FOK = "fok"


class ExecutionStyle(StrEnum):
    """Order execution strategy: cross spread (taker), rest passive quotes (maker), or hybrid."""

    TAKER = "taker"
    MAKER = "maker"
    HYBRID = "hybrid"


class OrderStatus(StrEnum):
    """Lifecycle status for submitted orders."""

    FILLED = "filled"
    PARTIAL = "partial"
    RESTING = "resting"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    DRY_RUN_FILLED = "dry_run_filled"


class MarketRung(BaseModel):
    """Metadata for a single threshold rung belonging to a ladder event."""

    model_config = ConfigDict(frozen=True)

    market_id: str = Field(..., min_length=1, description="Exchange-specific ticker or token ID.")
    event_id: str = Field(..., min_length=1, description="Parent ladder event identifier.")
    exchange: ExchangeName = Field(default=ExchangeName.KALSHI)
    threshold: float = Field(..., description="Absolute threshold T; pays $1 if outcome >= T (or floor for between / cap for less).")
    strike_type: str = Field(
        default="greater",
        description="Kalshi strike type: 'greater', 'less', or 'between'.",
    )
    cap_threshold: float | None = Field(
        default=None,
        description="Optional upper strike bound for 'between' or 'less' bucket contracts.",
    )
    delta_from_spot: float | None = Field(
        default=None,
        description="Optional relative delta k = T - spot_reference at market open.",
    )
    tick_size: float = Field(default=0.01, gt=0.0, le=0.1)
    open_time: datetime | None = Field(default=None, description="Scheduled market open (UTC).")
    close_time: datetime | None = Field(default=None, description="Scheduled market close (UTC).")

    @model_validator(mode="after")
    def _validate_times(self) -> MarketRung:
        if self.open_time and self.close_time and self.close_time <= self.open_time:
            raise ValueError("close_time must be strictly after open_time")
        return self


class OrderbookLevel(BaseModel):
    """Single price level on one side of a binary prediction-market orderbook."""

    model_config = ConfigDict(frozen=True)

    price: float = Field(..., ge=0.0, le=1.0, description="YES probability/dollar price in [0, 1].")
    size: int = Field(..., gt=0, description="Available contract quantity at this level.")


class OrderbookSnapshot(BaseModel):
    """Point-in-time L2 orderbook snapshot for a single threshold rung."""

    model_config = ConfigDict(frozen=True)

    market_id: str = Field(..., min_length=1)
    event_id: str = Field(..., min_length=1)
    threshold: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    bids: list[OrderbookLevel] = Field(
        default_factory=list,
        description="YES bids sorted descending by price (best bid first).",
    )
    asks: list[OrderbookLevel] = Field(
        default_factory=list,
        description="YES asks sorted ascending by price (best ask first).",
    )
    sequence: int = Field(default=0, ge=0)

    @field_validator("bids")
    @classmethod
    def _sort_and_validate_bids(cls, levels: list[OrderbookLevel]) -> list[OrderbookLevel]:
        return sorted(levels, key=lambda lvl: lvl.price, reverse=True)

    @field_validator("asks")
    @classmethod
    def _sort_and_validate_asks(cls, levels: list[OrderbookLevel]) -> list[OrderbookLevel]:
        return sorted(levels, key=lambda lvl: lvl.price)

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_bid_size(self) -> int:
        return self.bids[0].size if self.bids else 0

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def best_ask_size(self) -> int:
        return self.asks[0].size if self.asks else 0

    @property
    def is_two_sided(self) -> bool:
        return self.best_bid is not None and self.best_ask is not None

    @property
    def spread(self) -> float | None:
        if not self.is_two_sided:
            return None
        assert self.best_ask is not None and self.best_bid is not None
        return self.best_ask - self.best_bid

    @property
    def midpoint(self) -> float | None:
        """Diagnostic midpoint ONLY. Never use midpoint to compute executable trading edge."""
        if not self.is_two_sided:
            return None
        assert self.best_ask is not None and self.best_bid is not None
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def is_crossed(self) -> bool:
        if not self.is_two_sided:
            return False
        assert self.best_ask is not None and self.best_bid is not None
        return self.best_bid >= self.best_ask


class CrossRungArbitrage(BaseModel):
    """Detected cross-rung monotonicity violation: bid at higher threshold > ask at lower.

    Buying YES at `lower_best_ask` (T_low) and selling YES at `higher_best_bid` (T_high)
    locks in guaranteed gross profit `higher_best_bid - lower_best_ask` across all outcomes.
    """

    model_config = ConfigDict(frozen=True)

    lower_market_id: str
    lower_threshold: float
    lower_best_ask: float
    higher_market_id: str
    higher_threshold: float
    higher_best_bid: float
    gross_lock_in: float


class MarketImpliedCDF(BaseModel):
    """Market-implied survival function P(Y >= T) reconstructed across all rungs of an event."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    timestamp: datetime
    thresholds: list[float]
    market_ids: list[str]
    bid_survival: list[float | None] = Field(
        description="Lower-bound survival curve from YES best bids."
    )
    ask_survival: list[float | None] = Field(
        description="Upper-bound survival curve from YES best asks."
    )
    mid_survival: list[float | None] = Field(
        description="Diagnostic midpoint survival curve (monotone-projected where present)."
    )
    implied_pmf: list[float] | None = Field(
        default=None,
        description="Optional implied (M+1)-bin discrete PMF derived from mid_survival.",
    )
    arbitrage_violations: list[CrossRungArbitrage] = Field(default_factory=list)


class ForecastDistribution(BaseModel):
    """Discrete probabilistic forecast over a threshold ladder.

    For sorted deltas k = [k_0, ..., k_{M-1}] relative to `reference_value`:
    - `survival_probs[j]` = P(Delta >= k_j) = P(Y >= reference_value + k_j)
    - `pmf_probs` has length M + 1 covering the mutually exclusive bins:
        bin 0: Delta < k_0
        bin i (1..M-1): k_{i-1} <= Delta < k_i
        bin M: Delta >= k_{M-1}
    """

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    reference_value: float = Field(
        default=0.0,
        description="Baseline spot/sensor reading y_0 such that absolute threshold T = y_0 + k.",
    )
    deltas: list[float] = Field(..., min_length=1)
    survival_probs: list[float] = Field(..., min_length=1)
    pmf_probs: list[float] = Field(..., min_length=2)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    market_probs: dict[str, float] = Field(
        default_factory=dict,
        description="Optional direct per-market_id YES probabilities (used for between/less bucket markets).",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_distribution(self) -> ForecastDistribution:
        m = len(self.deltas)
        if len(self.survival_probs) != m:
            raise ValueError(
                f"survival_probs length ({len(self.survival_probs)}) must match deltas length ({m})"
            )
        if len(self.pmf_probs) != m + 1:
            raise ValueError(
                f"pmf_probs length ({len(self.pmf_probs)}) must be len(deltas) + 1 ({m + 1})"
            )
        for i in range(1, m):
            if self.deltas[i] <= self.deltas[i - 1]:
                raise ValueError("deltas must be strictly increasing")
        for p in self.survival_probs:
            if not (0.0 - 1e-9 <= p <= 1.0 + 1e-9):
                raise ValueError(f"survival probability {p} out of [0, 1]")
        for i in range(1, m):
            if self.survival_probs[i] > self.survival_probs[i - 1] + 1e-7:
                raise ValueError(
                    "survival_probs must be non-increasing across increasing deltas "
                    f"(index {i-1}: {self.survival_probs[i-1]} < index {i}: {self.survival_probs[i]})"
                )
        for q in self.pmf_probs:
            if q < -1e-9 or q > 1.0 + 1e-9:
                raise ValueError(f"pmf probability {q} out of [0, 1]")
        pmf_sum = sum(self.pmf_probs)
        if abs(pmf_sum - 1.0) > 1e-5:
            raise ValueError(f"pmf_probs must sum to 1.0 (got {pmf_sum:.8f})")
        return self

    @property
    def thresholds(self) -> list[float]:
        """Absolute threshold values T_j = reference_value + k_j."""
        return [self.reference_value + k for k in self.deltas]

    def prob_at_or_above(self, threshold: float, tol: float = 1e-3) -> float | None:
        """Return P(Y >= threshold) for an absolute rung threshold matching the ladder grid."""
        target_delta = threshold - self.reference_value
        for delta, prob in zip(self.deltas, self.survival_probs, strict=True):
            if abs(delta - target_delta) <= tol:
                return prob
        return None


class RiskLimits(BaseModel):
    """Strict risk guardrails enforced before any order is emitted."""

    model_config = ConfigDict(frozen=True)

    max_lots_per_trade: int = Field(
        default=100, ge=1, description="Hard contract cap on any single order."
    )
    max_lots_per_rung: int = Field(
        default=100, ge=1, description="Cumulative contract cap per rung within an event."
    )
    max_fills_per_rung: int = Field(
        default=0,
        ge=0,
        description="Maximum number of separate fills/entries allowed per rung (0 = unlimited).",
    )
    max_lots_per_event: int = Field(
        default=500, ge=1, description="Cumulative contract cap across all rungs of an event."
    )
    max_notional_per_event_usd: float = Field(
        default=500.0, gt=0.0, description="Maximum dollar capital risked on a single event."
    )
    daily_max_loss_usd: float = Field(
        default=500.0, gt=0.0, description="Daily max-loss kill switch threshold in USD."
    )
    min_net_edge: float = Field(
        default=0.10,
        ge=0.0,
        le=0.50,
        description="Minimum required net edge after taker fees (default 10%).",
    )
    max_net_edge: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Maximum allowed net edge; rejects suspicious stale-data outliers.",
    )
    max_spread: float = Field(
        default=0.25, gt=0.0, le=1.0, description="Reject quotes wider than this spread."
    )
    max_quote_age_seconds: float = Field(
        default=5.0, gt=0.0, description="Reject orderbook snapshots older than this age."
    )
    snipe_window_seconds: float = Field(
        default=900.0,
        gt=0.0,
        description="Active trading window after market open (default 15 minutes).",
    )
    min_executable_price: float = Field(default=0.02, ge=0.01, lt=0.50)
    max_executable_price: float = Field(default=0.98, gt=0.50, le=0.99)
    market_prior_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.50,
        description="Logit-space shrinkage weight toward market midpoint (0.0 disables).",
    )
    prob_floor: float = Field(
        default=0.0,
        ge=0.0,
        le=0.20,
        description="Lower clamp on effective model probability to prevent tail overconfidence.",
    )
    prob_ceil: float = Field(
        default=1.0,
        ge=0.80,
        le=1.0,
        description="Upper clamp on effective model probability to prevent tail overconfidence.",
    )
    kelly_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fractional-Kelly sizing multiplier (0.0 disables, 0.25 = quarter-Kelly).",
    )
    bankroll_usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional account bankroll in USD used when kelly_fraction > 0.",
    )

    @model_validator(mode="after")
    def _validate_consistency(self) -> RiskLimits:
        if self.min_executable_price >= self.max_executable_price:
            raise ValueError("min_executable_price must be < max_executable_price")
        if self.max_lots_per_rung < self.max_lots_per_trade:
            raise ValueError("max_lots_per_rung must be >= max_lots_per_trade")
        if self.max_lots_per_event < self.max_lots_per_rung:
            raise ValueError("max_lots_per_event must be >= max_lots_per_rung")
        return self


class EdgeSignal(BaseModel):
    """Actionable trading signal evaluated strictly against executable bid/ask minus fees."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    market_id: str
    threshold: float
    side: OrderSide
    model_prob: float = Field(..., ge=0.0, le=1.0)
    executable_price: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="YES best ask (for BUY_YES) or YES best bid (for SELL_YES).",
    )
    fee_per_contract: float = Field(..., ge=0.0)
    gross_edge: float
    net_edge: float
    available_size: int = Field(..., gt=0)
    is_maker: bool = Field(default=False)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def contract_cost_usd(self) -> float:
        """Capital outlay per contract before fees (YES price if long, NO price = 1-bid if short)."""
        if self.side == OrderSide.BUY_YES:
            return self.executable_price
        return 1.0 - self.executable_price


class OrderRequest(BaseModel):
    """Validated order submission payload passed to an ExchangeAdapter."""

    model_config = ConfigDict(frozen=True)

    client_order_id: str = Field(..., min_length=1)
    event_id: str = Field(..., min_length=1)
    market_id: str = Field(..., min_length=1)
    threshold: float
    side: OrderSide
    limit_price: float = Field(
        ...,
        gt=0.0,
        lt=1.0,
        description="YES limit price in [0.01, 0.99] (max pay for BUY_YES, min sell for SELL_YES).",
    )
    quantity: int = Field(..., gt=0)
    order_type: OrderType = Field(default=OrderType.IOC)
    expected_net_edge: float
    model_prob: float = Field(..., ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class OrderFill(BaseModel):
    """Execution receipt returned by an ExchangeAdapter."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    client_order_id: str
    event_id: str
    market_id: str
    threshold: float
    side: OrderSide
    status: OrderStatus
    filled_quantity: int = Field(..., ge=0)
    resting_quantity: int = Field(default=0, ge=0)
    average_price: float = Field(..., ge=0.0, le=1.0)
    fee_usd: float = Field(..., ge=0.0)
    is_dry_run: bool = Field(default=True)
    reason: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SniperConfig(BaseModel):
    """Runtime configuration for OpeningQuoteSniper, defaulting safely to dry-run."""

    model_config = ConfigDict(frozen=True)

    exchange: ExchangeName = Field(default=ExchangeName.KALSHI)
    mode: TradingMode = Field(default=TradingMode.DRY_RUN)
    confirm_live_trading: bool = Field(default=False)
    live_confirmation_phrase: str = Field(default="")
    order_type: OrderType = Field(default=OrderType.IOC)
    execution_style: ExecutionStyle = Field(default=ExecutionStyle.TAKER)
    maker_ttl_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=3600.0,
        description="If > 0, cancel unfilled resting maker orders after this many seconds.",
    )
    precache_lead_seconds: float = Field(default=15.0, ge=0.0, le=600.0)
    risk_limits: RiskLimits = Field(default_factory=RiskLimits)

    @property
    def is_dry_run(self) -> bool:
        return self.mode == TradingMode.DRY_RUN

    def validate_live_authorization(self, has_credentials: bool) -> None:
        """Enforce explicit credentials + confirmation before allowing live order routing."""
        if self.mode == TradingMode.DRY_RUN:
            return
        if not has_credentials:
            raise PermissionError(
                "Refusing to start in LIVE mode without explicit exchange credentials."
            )
        if not self.confirm_live_trading:
            raise PermissionError(
                "Refusing to start in LIVE mode: confirm_live_trading must be True."
            )
        if self.live_confirmation_phrase != LIVE_TRADING_CONFIRMATION_PHRASE:
            raise PermissionError(
                "Refusing to start in LIVE mode: invalid live_confirmation_phrase "
                f"(expected '{LIVE_TRADING_CONFIRMATION_PHRASE}')."
            )


class CalibrationMetrics(BaseModel):
    """Probabilistic calibration and market-disagreement diagnostics."""

    model_config = ConfigDict(frozen=True)

    n_samples: int = Field(..., ge=1)
    brier_score: float = Field(..., ge=0.0, le=1.0)
    per_rung_brier: dict[float, float]
    crps: float = Field(..., ge=0.0)
    log_loss: float = Field(..., ge=0.0)
    edge_realized_corr_pearson: float | None = None
    edge_realized_corr_spearman: float | None = None


class BacktestTrade(BaseModel):
    """Settled trade record produced by the event-driven backtester."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    market_id: str
    threshold: float
    trade_date: date
    timestamp: datetime
    side: OrderSide
    quantity: int = Field(..., gt=0)
    entry_price: float = Field(..., ge=0.0, le=1.0)
    model_prob: float = Field(..., ge=0.0, le=1.0)
    perceived_net_edge: float
    fee_usd: float = Field(..., ge=0.0)
    realized_value: float
    settled_yes: bool
    gross_pnl_usd: float
    net_pnl_usd: float
    realized_return_per_contract: float


class DailyPnL(BaseModel):
    """Aggregated daily performance record."""

    model_config = ConfigDict(frozen=True)

    trade_date: date
    trades: int = Field(..., ge=0)
    contracts: int = Field(..., ge=0)
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float


class BacktestReport(BaseModel):
    """Comprehensive out-of-sample event-driven backtest report."""

    model_config = ConfigDict(frozen=True)

    total_events: int
    markets_traded: int
    total_trades: int
    total_contracts: int
    gross_pnl_usd: float
    total_fees_usd: float
    net_pnl_usd: float
    win_rate: float = Field(..., ge=0.0, le=1.0)
    profitable_day_rate: float = Field(..., ge=0.0, le=1.0)
    avg_daily_pnl_usd: float
    median_daily_pnl_usd: float
    best_day_pnl_usd: float
    worst_day_pnl_usd: float
    daily_sharpe: float
    annualized_sharpe: float
    max_drawdown_usd: float = Field(..., ge=0.0)
    edge_realized_corr_pearson: float | None = None
    edge_realized_corr_spearman: float | None = None
    model_brier_score: float | None = None
    model_crps: float | None = None
    market_brier_score: float | None = None
    kill_switch_days: int = Field(default=0, ge=0)
    daily_pnl: list[DailyPnL] = Field(default_factory=list)
    trades: list[BacktestTrade] = Field(default_factory=list)

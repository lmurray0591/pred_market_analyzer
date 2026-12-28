"""Environment-driven configuration for the cross-platform arbitrage & +EV subsystem."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


class ArbConfig(BaseModel):
    """Immutable runtime configuration loaded from environment variables and CLI overrides."""

    model_config = ConfigDict(frozen=True)

    # Venue REST endpoints
    kalshi_read_base_url: str = "https://external-api-read.kalshi.com/trade-api/v2"
    kalshi_write_base_url: str = "https://external-api.kalshi.com/trade-api/v2"
    kalshi_fallback_base_url: str = "https://api.elections.kalshi.com/trade-api/v2"
    polymarket_us_gateway_url: str = "https://gateway.polymarket.us"
    polymarket_us_api_url: str = "https://api.polymarket.us"
    the_odds_api_base_url: str = "https://api.the-odds-api.com/v4"
    sharpapi_base_url: str = "https://api.sharpapi.io/api/v1"

    # Bankroll & risk sizing
    bankroll_usd: float = Field(default=500.0, gt=0.0)
    kalshi_bankroll_share: float = Field(default=0.35, gt=0.0, le=1.0)
    polymarket_bankroll_share: float = Field(default=0.35, gt=0.0, le=1.0)
    sportsbook_bankroll_share: float = Field(default=0.30, gt=0.0, le=1.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    max_stake_per_trade_usd: float = Field(default=25.0, gt=0.0)
    max_exposure_per_event_usd: float = Field(default=50.0, gt=0.0)
    daily_max_loss_usd: float = Field(default=50.0, gt=0.0)
    max_book_stake_usd: float = Field(default=100.0, gt=0.0)
    min_book_depth_multiplier: float = Field(default=1.5, ge=1.0)
    min_contracts: int = Field(default=5, ge=1)

    # Detection thresholds (Stage 2 approved)
    min_ev_maker: float = Field(default=0.015, ge=0.0)
    min_ev_taker: float = Field(default=0.025, ge=0.0)
    min_arb_net_roi: float = Field(default=0.012, ge=0.0)
    arb_slippage_per_contract: float = Field(default=0.005, ge=0.0)
    min_entertainment_apr: float = Field(default=0.30, ge=0.0)
    min_entertainment_net_spread: float = Field(default=0.015, ge=0.0)
    min_entertainment_convergence_gross: float = Field(default=0.025, ge=0.0)
    min_entertainment_depth_usd: float = Field(default=100.0, ge=0.0)
    min_executable_price: float = Field(default=0.05, gt=0.0, lt=0.5)
    max_executable_price: float = Field(default=0.95, gt=0.5, lt=1.0)
    allow_nfl_minor_tie_arb: bool = False
    allow_mlb_pm_rainout_arb: bool = False

    # Post-Dec 31 steady-state fee parameters
    kalshi_direct_member: bool = True
    polymarket_us_taker_rate: float = Field(default=0.0695, ge=0.0)

    # The Odds API credit-budget guard ($0/mo free tier = 500 credits/month)
    odds_api_max_monthly_credits: int = Field(default=450, ge=0)
    odds_api_daily_credit_budget: int = Field(default=15, ge=0)

    # Gate 1 quantitative validation thresholds
    gate1_min_signals: int = Field(default=100, ge=1)
    gate1_min_signals_per_week: float = Field(default=20.0, gt=0.0)
    gate1_min_ev_clv: float = Field(default=0.015, ge=0.0)
    gate1_max_clv_pvalue: float = Field(default=0.05, gt=0.0, lt=1.0)
    gate1_min_arb_roi: float = Field(default=0.012, ge=0.0)
    gate1_min_persistence_rate: float = Field(default=0.60, ge=0.0, le=1.0)

    # Local-first persistence & alerting
    db_path: Path = Path("data/arbitrage/paper_ledger.db")
    audit_dir: Path = Path("data/arbitrage")
    webhook_url: str = ""
    polymarket_stopgap_cooldown_seconds: float = Field(default=300.0, ge=0.0)

    def venue_bankroll_usd(self, venue: str) -> float:
        v = venue.lower()
        if v == "kalshi":
            return self.bankroll_usd * self.kalshi_bankroll_share
        if v == "polymarket_us":
            return self.bankroll_usd * self.polymarket_bankroll_share
        return self.bankroll_usd * self.sportsbook_bankroll_share

    @classmethod
    def from_env(cls) -> ArbConfig:
        """Load configuration from environment variables with safe Phase 1 defaults."""
        kalshi_base = os.environ.get("KALSHI_BASE_URL", "").strip()
        kalshi_read = (
            os.environ.get("KALSHI_READ_BASE_URL", "").strip()
            or kalshi_base
            or "https://external-api-read.kalshi.com/trade-api/v2"
        )
        kalshi_write = (
            os.environ.get("KALSHI_WRITE_BASE_URL", "").strip()
            or kalshi_base
            or "https://external-api.kalshi.com/trade-api/v2"
        )
        db_raw = os.environ.get("ARB_DB_PATH", "").strip()
        audit_raw = os.environ.get("ARB_AUDIT_DIR", "").strip()

        return cls(
            kalshi_read_base_url=kalshi_read,
            kalshi_write_base_url=kalshi_write,
            polymarket_us_gateway_url=(
                os.environ.get("POLYMARKET_US_GATEWAY_URL", "").strip()
                or "https://gateway.polymarket.us"
            ),
            polymarket_us_api_url=(
                os.environ.get("POLYMARKET_US_API_URL", "").strip() or "https://api.polymarket.us"
            ),
            bankroll_usd=_env_float("ARB_BANKROLL_USD", 500.0),
            kelly_fraction=_env_float("ARB_KELLY_FRACTION", 0.25),
            max_stake_per_trade_usd=_env_float("ARB_MAX_STAKE_PER_TRADE_USD", 25.0),
            max_exposure_per_event_usd=_env_float("ARB_MAX_EXPOSURE_PER_EVENT_USD", 50.0),
            daily_max_loss_usd=_env_float("ARB_DAILY_MAX_LOSS_USD", 50.0),
            max_book_stake_usd=_env_float("ARB_MAX_BOOK_STAKE_USD", 100.0),
            min_ev_maker=_env_float("ARB_MIN_EV_MAKER", 0.015),
            min_ev_taker=_env_float("ARB_MIN_EV_TAKER", 0.025),
            min_arb_net_roi=_env_float("ARB_MIN_ARB_NET_ROI", 0.012),
            min_entertainment_apr=_env_float("ARB_MIN_ENTERTAINMENT_APR", 0.30),
            kalshi_direct_member=_env_bool("KALSHI_DIRECT_MEMBER", True),
            odds_api_max_monthly_credits=_env_int("ODDS_API_MAX_MONTHLY_CREDITS", 450),
            odds_api_daily_credit_budget=_env_int("ODDS_API_DAILY_CREDIT_BUDGET", 15),
            db_path=Path(db_raw) if db_raw else Path("data/arbitrage/paper_ledger.db"),
            audit_dir=Path(audit_raw) if audit_raw else Path("data/arbitrage"),
            webhook_url=os.environ.get("ARB_WEBHOOK_URL", "").strip(),
        )

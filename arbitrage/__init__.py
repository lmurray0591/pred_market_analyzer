"""Cross-platform prediction market arbitrage & sharp-consensus +EV subsystem.

Co-located alongside `src/` with zero breaking changes to existing threshold-ladder workflows.
"""

from __future__ import annotations

__version__ = "0.1.0"

from arbitrage.config import ArbConfig
from arbitrage.schemas import (
    ArbSignal,
    AuthStatus,
    BookLevel,
    CanonicalEvent,
    ClvSnapshot,
    EntertainmentDislocationSignal,
    EvSignal,
    ExecutionReceipt,
    ExecutionRole,
    Gate1Metrics,
    League,
    MarketCategory,
    MatchedMarketPair,
    PaperTrade,
    SettlementRuleCompat,
    SignalStrategy,
    Venue,
    VenueQuote,
)

__all__ = [
    "__version__",
    "ArbConfig",
    "ArbSignal",
    "AuthStatus",
    "BookLevel",
    "CanonicalEvent",
    "ClvSnapshot",
    "EntertainmentDislocationSignal",
    "EvSignal",
    "ExecutionReceipt",
    "ExecutionRole",
    "Gate1Metrics",
    "League",
    "MarketCategory",
    "MatchedMarketPair",
    "PaperTrade",
    "SettlementRuleCompat",
    "SignalStrategy",
    "Venue",
    "VenueQuote",
]

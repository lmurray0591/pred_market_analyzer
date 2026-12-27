"""Opt-in live network smoke tests (`pytest -m live`).

Strictly non-destructive:
- Public reads hit real Kalshi and Polymarket US REST APIs with zero authentication.
- Authenticated checks (only when env credentials are set) call read-only balance endpoints
  and Polymarket US `/v1/orders/preview` — NEVER submitting live orders.
"""

from __future__ import annotations

import pytest

from arbitrage.config import ArbConfig
from arbitrage.connectors.kalshi import KalshiArbConnector
from arbitrage.connectors.polymarket_us import PolymarketUSConnector
from arbitrage.matcher import match_quotes
from arbitrage.schemas import League


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_public_kalshi_and_polymarket_us_matching() -> None:
    cfg = ArbConfig.from_env()
    leagues = [League.NFL, League.NBA, League.OSCARS]

    async with KalshiArbConnector(cfg) as kalshi:
        k_quotes = await kalshi.fetch_quotes(
            leagues, include_orderbook=False, max_markets_per_series=60
        )

    async with PolymarketUSConnector(cfg) as pm:
        pm_quotes = await pm.fetch_quotes(leagues, include_orderbook=True, max_markets=40)

    assert len(k_quotes) > 0, "Expected live public Kalshi quotes"
    assert len(pm_quotes) > 0, "Expected live public Polymarket US quotes"

    pairs = match_quotes(k_quotes, pm_quotes, hedge_mode=False)
    verified_pairs = [p for p in pairs if p.side_orientation_verified]
    assert len(verified_pairs) >= 1, (
        f"Expected >=1 verified cross-venue pair from live public feeds "
        f"(kalshi={len(k_quotes)}, pm_us={len(pm_quotes)})"
    )


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_authenticated_dry_run_if_configured() -> None:
    cfg = ArbConfig.from_env()

    async with KalshiArbConnector(cfg) as kalshi:
        status_k = await kalshi.verify_auth()
        assert status_k.ok is True
        if status_k.configured:
            assert status_k.authenticated is True
            assert status_k.balance_usd is not None and status_k.balance_usd >= 0.0

    async with PolymarketUSConnector(cfg) as pm:
        status_pm = await pm.verify_auth(run_preview=pm.has_credentials)
        assert status_pm.ok is True
        if status_pm.configured:
            assert status_pm.authenticated is True
            assert status_pm.balance_usd is not None and status_pm.balance_usd >= 0.0
